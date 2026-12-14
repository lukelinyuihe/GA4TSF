import math
from tqdm import tqdm
import config as cfg
import train_utils
import numpy as np
import conflict_utils
import os
from collections import deque, defaultdict
import torch

def normal():
    # preprocessing
    train_utils.reproducible_processing()
    train_loader, val_loader, test_loader, model, criterion, optimizer, scheduler, scaler = train_utils.ts_initializing()

    # initialize
    best_val_loss = math.inf
    patience_counter = 0
    best_state = None
    step_idx = 0

    # recorder
    epoch_val_losses = []
    epoch_boundaries = []
    step_train_losses = []
    step_sample_idx = [] 
    step_sample_norm_flat = []
    step_sample_norm_layer = []
    step_sample_norm_param = []
    step_mean_dot_flat = []
    step_mean_dot_layer = []
    step_mean_dot_param = []
    step_pairwise_dot_flat = []
    step_pairwise_dot_layer = []
    step_pairwise_dot_param = []

    for epoch in tqdm(range(cfg.EPOCHS), desc="Epochs"):

        # train
        model.train()
        for X_batch, y_batch, batch_idx in train_loader:
            X_batch, y_batch = X_batch.to(cfg.DEVICE), y_batch.to(cfg.DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            per_sample_grads = conflict_utils.compute_per_sample_grads_for_record(model, criterion, X_batch, y_batch) # {param_name:[batch_size, *param_shape], ...}
            flat_grads = conflict_utils.get_flat_grads(per_sample_grads)
            param_grads = conflict_utils.get_param_grads(per_sample_grads)
            layer_grads = conflict_utils.get_layer_grads(per_sample_grads)
            layer_names = list(layer_grads.keys())
            param_names = list(param_grads.keys())
            stats = conflict_utils.get_stats(flat_grads, param_grads, layer_grads)

            loss.backward()
            optimizer.step()
            step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, loss.item(), step_idx, step_sample_idx, batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats)

        # eval
        val_loss = train_utils.get_val_loss(model, val_loader, criterion)
        scheduler.step(val_loss)
        epoch_val_losses, epoch_boundaries = train_utils.epoch_recorder(epoch_val_losses, val_loss, epoch_boundaries, step_idx)

        # early stop
        should_stop, best_val_loss, patience_counter, best_state = train_utils.check_early_stop(val_loss, best_val_loss, patience_counter, model, best_state)
        if should_stop:
            print(f"Early stop at epoch {epoch+1}")
            break

    os.makedirs(f"{cfg.OUTPUT_DIR}", exist_ok=True)
    np.savez(f"{cfg.OUTPUT_DIR}/conflict.npz", 
             step_sample_idx=np.array(step_sample_idx, dtype=object),                 # sample_ids in each batch
             layer_names=np.array(layer_names),                                       # list of strings
             param_names=np.array(param_names),                                       # list of strings
             step_sample_norm_flat=np.array(step_sample_norm_flat, dtype=object),     # norm of sample gradients in each batch
             step_sample_norm_layer=np.array(step_sample_norm_layer, dtype=object),   # norm of each layer, of sample gradients in each batch
             step_sample_norm_param=np.array(step_sample_norm_param, dtype=object),   # norm of each param, of sample gradients in each batch
             step_mean_dot_flat=np.array(step_mean_dot_flat, dtype=object),           # dot value between each sample and mean of other samples, in each batch
             step_mean_dot_layer=np.array(step_mean_dot_layer, dtype=object),         # dot value of each layer, between each sample and mean of other samples, in each batch
             step_mean_dot_param=np.array(step_mean_dot_param, dtype=object),         # dot value of each param, between each sample and mean of other samples, in each batch
             step_pairwise_dot_flat=np.array(step_pairwise_dot_flat, dtype=object),   # dot value between each sample pair, in each batch
             step_pairwise_dot_layer=np.array(step_pairwise_dot_layer, dtype=object), # dot value of each layer, between each sample pair, in each batch
             step_pairwise_dot_param=np.array(step_pairwise_dot_param, dtype=object)  # dot value of each param, between each sample pair, in each batch
             )
    np.savez(f"{cfg.OUTPUT_DIR}/loss.npz", 
             epoch_val_loss=epoch_val_losses,    # val loss of each epoch
             step_train_loss=step_train_losses,  # train loss of each step
             epoch_boundaries=epoch_boundaries)  # global step index when each epoch ends
    # test
    train_utils.test(model, best_state, test_loader, scaler)

def gradient_alignment(only_harmful=False, ga_method="pcgrad", first_target_window=None, target_epoch=None):

    def mean_grad_norm(grads):
        sq = 0.0
        for g in grads.values():
            sq = sq + g.detach().float().mean(dim=0).pow(2).sum()
        return sq.sqrt()

    # preprocessing
    train_utils.reproducible_processing()
    train_loader, val_loader, test_loader, model, criterion, optimizer, scheduler, scaler = train_utils.ts_initializing()

    # initialize
    best_val_loss = math.inf
    patience_counter = 0
    best_state = None
    step_idx = 0
    sample_harm_history = defaultdict(list) # {sample_global_idx:[conflict1 lag0 loss delta, conflict2...], ...}

    # recorder
    epoch_val_losses = []
    epoch_boundaries = []
    step_train_losses = []
    step_sample_idx = [] 
    step_sample_norm_flat = []
    step_sample_norm_layer = []
    step_sample_norm_param = []
    step_mean_dot_flat = []
    step_mean_dot_layer = []
    step_mean_dot_param = []
    step_pairwise_dot_flat = []
    step_pairwise_dot_layer = []
    step_pairwise_dot_param = []
    old_new_sim = []
    old_new_ratio = []
    step_n_pairs = [] # extreme-normal sample pairs count in each steps
    cov_extreme_all = train_loader.dataset.cov_extreme.bool()

    if cfg.USE_REQUEUE:
        batch_iter = train_utils.RequeueBatches(train_loader.dataset, cfg.BATCH_SIZE, cfg.RESAMPLE_PATIENCE)
    else:
        batch_iter = train_loader          # 原来的DataLoader，完全不动
    epoch_requeue_events = []              # 每个epoch放尾端的次数

    for epoch in tqdm(range(cfg.EPOCHS), desc="Epochs"):

        # train
        model.train()
        for X_batch, y_batch, batch_idx in batch_iter:
            X_batch, y_batch = X_batch.to(cfg.DEVICE), y_batch.to(cfg.DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            per_sample_grads_for_calc = conflict_utils.compute_per_sample_grads_for_calc(model, criterion, X_batch, y_batch)
            per_sample_grads_for_record = conflict_utils.compute_per_sample_grads_for_record(model, criterion, X_batch, y_batch)
            flat_grads = conflict_utils.get_flat_grads(per_sample_grads_for_record)
            param_grads = conflict_utils.get_param_grads(per_sample_grads_for_record)
            layer_grads = conflict_utils.get_layer_grads(per_sample_grads_for_record)
            layer_names = list(layer_grads.keys())
            param_names = list(param_grads.keys())
            stats = conflict_utils.get_stats(flat_grads, param_grads, layer_grads)
            if cfg.USE_PRIOR_KNOWLEDGE:
                pair_mask = conflict_utils.build_pair_mask(cov_extreme_all[batch_idx])   # batch_idx 在 CPU，mask 也在 CPU
            else:
                B_cur = len(batch_idx)
                pair_mask = ~torch.eye(B_cur, dtype=torch.bool) 
            if cfg.USE_REQUEUE:
                pair_mask = batch_iter.mask_exhausted(pair_mask, batch_idx)   # 次数满的样本对不再对齐

            #do_align = False
            do_align = (epoch + 1) >= cfg.START_HANDLING_EPOCH
            #do_align = first_target_window is not None and (first_target_window[0] <= step_idx <= first_target_window[1])
            #do_align = epoch == target_epoch
            aligned_pairs = []
            if do_align:
                n_pairs = int(pair_mask.sum().item() // 2)
                if only_harmful:
                    aligned_grads = conflict_utils.pcgrad_harmful(
                        per_sample_grads_for_calc, batch_idx, sample_harm_history
                    )
                else:
                    if ga_method == "pcgrad":
                        if cfg.USE_GROUP_BY_LABEL:
                            labels = cov_extreme_all[batch_idx] # (B, C)，当前batch B个样本，C个协变量的label
                            group_grads, inverse, counts = conflict_utils.group_by_label(
                                per_sample_grads_for_calc, labels) # 分组取均值，group_grads是组梯度；inverse记录每个样本属于哪一组；counts记录每组有几个样本
                            G = len(counts)
                            group_mask = ~torch.eye(G, dtype=torch.bool) # 任两个组梯度之间都要经过pcgrad
                            aligned_group, group_pairs = conflict_utils.pcgrad(
                                group_grads, pair_mask=group_mask, return_pairs=True)
                            aligned_grads = conflict_utils.ungroup_grads(aligned_group, inverse) # 只是把组梯度复制给组里的每个样本，为了按组大小加权
                            aligned_pairs = conflict_utils.group_pairs_to_sample_pairs(group_pairs, inverse)
                            n_pairs = G * (G - 1) // 2          # 覆盖上面的 n_pairs（单位变成组对）
                        if cfg.USE_REQUEUE:
                            aligned_grads, aligned_pairs = conflict_utils.pcgrad(per_sample_grads_for_calc, pair_mask=pair_mask, return_pairs=True)
                        else:
                            #aligned_grads = conflict_utils.pcgrad(per_sample_grads_for_calc)
                            aligned_grads = conflict_utils.pcgrad(per_sample_grads_for_calc, pair_mask=pair_mask)
                    elif ga_method == "gradops":
                        aligned_grads = conflict_utils.gradops(per_sample_grads_for_calc)
                    else:
                        print("ga_method not defined.")

                # norm_control
                #ref_norm = mean_grad_norm(per_sample_grads)
                #new_norm = mean_grad_norm(aligned_grads)
                #if new_norm > ref_norm:
                #    scale = ref_norm / (new_norm + 1e-12)
                #    aligned_grads = {n: g * scale.to(g.dtype) for n, g in aligned_grads.items()}
                
            else:
                aligned_grads = per_sample_grads_for_calc
                n_pairs = 0

            step_n_pairs.append(n_pairs)
            sim, ratio = conflict_utils.sim_and_norm_ratio(per_sample_grads_for_calc, aligned_grads)
            old_new_sim.append(sim)
            old_new_ratio.append(ratio)
            conflict_utils.apply_aligned_grads(model, aligned_grads)
            optimizer.step()
            if only_harmful:
                conflict_utils.update_harm_history(
                    stats["mean_dot_flat"], batch_idx, step_train_losses, sample_harm_history
                )
            step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, loss.item(), step_idx, step_sample_idx, batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats)
            if cfg.USE_REQUEUE:
                batch_iter.requeue(aligned_pairs, batch_idx)

        epoch_requeue_events.append(batch_iter.n_requeue if cfg.USE_REQUEUE else 0)

        # eval
        val_loss = train_utils.get_val_loss(model, val_loader, criterion)
        scheduler.step(val_loss)
        epoch_val_losses, epoch_boundaries = train_utils.epoch_recorder(epoch_val_losses, val_loss, epoch_boundaries, step_idx)

        # early stop
        should_stop, best_val_loss, patience_counter, best_state = train_utils.check_early_stop(val_loss, best_val_loss, patience_counter, model, best_state)
        if should_stop:
            print(f"Early stop at epoch {epoch+1}")
            break

    os.makedirs(f"{cfg.OUTPUT_DIR}", exist_ok=True)
    np.savez(f"{cfg.OUTPUT_DIR}/conflict.npz", 
             step_sample_idx=np.array(step_sample_idx, dtype=object),                 # sample_ids in each batch
             layer_names=np.array(layer_names),                                       # list of strings
             param_names=np.array(param_names),                                       # list of strings
             step_sample_norm_flat=np.array(step_sample_norm_flat, dtype=object),     # norm of sample gradients in each batch
             step_sample_norm_layer=np.array(step_sample_norm_layer, dtype=object),   # norm of each layer, of sample gradients in each batch
             step_sample_norm_param=np.array(step_sample_norm_param, dtype=object),   # norm of each param, of sample gradients in each batch
             step_mean_dot_flat=np.array(step_mean_dot_flat, dtype=object),           # dot value between each sample and mean of other samples, in each batch
             step_mean_dot_layer=np.array(step_mean_dot_layer, dtype=object),         # dot value of each layer, between each sample and mean of other samples, in each batch
             step_mean_dot_param=np.array(step_mean_dot_param, dtype=object),         # dot value of each param, between each sample and mean of other samples, in each batch
             step_pairwise_dot_flat=np.array(step_pairwise_dot_flat, dtype=object),   # dot value between each sample pair, in each batch
             step_pairwise_dot_layer=np.array(step_pairwise_dot_layer, dtype=object), # dot value of each layer, between each sample pair, in each batch
             step_pairwise_dot_param=np.array(step_pairwise_dot_param, dtype=object),  # dot value of each param, between each sample pair, in each batch
             old_new_sim=np.array(old_new_sim),
             old_new_ratio=np.array(old_new_ratio),
             step_n_pairs=np.array(step_n_pairs)
             )
    np.savez(f"{cfg.OUTPUT_DIR}/loss.npz", 
             epoch_val_loss=epoch_val_losses,    # val loss of each epoch
             step_train_loss=step_train_losses,  # train loss of each step
             epoch_boundaries=epoch_boundaries,  # global step index when each epoch ends
             epoch_requeue_events=np.array(epoch_requeue_events))

    # test
    train_utils.test(model, best_state, test_loader, scaler)

def reorder(harmful=False, method="queue"):
    """
        method:
            - "queue": move to the last batch of this epoch
            - "swap": swap with the batch that meet the conditions
            - "step": push back n steps
    """

    # preprocessing
    train_utils.reproducible_processing()
    train_loader, val_loader, test_loader, model, criterion, optimizer, scheduler, scaler = train_utils.ts_initializing()

    # initialize
    best_val_loss = math.inf
    patience_counter = 0
    best_state = None
    step_idx = 0

    # recorder
    epoch_val_losses = []
    epoch_boundaries = []
    step_train_losses = []
    step_sample_idx = [] 
    step_sample_norm_flat = []
    step_sample_norm_layer = []
    step_sample_norm_param = []
    step_mean_dot_flat = []
    step_mean_dot_layer = []
    step_mean_dot_param = []
    step_pairwise_dot_flat = []
    step_pairwise_dot_layer = []
    step_pairwise_dot_param = []

    sample_harm_history = defaultdict(list) if harmful else None # {sample_global_id:[loss deltas when the sample take part in conflict]}

    for epoch in tqdm(range(cfg.EPOCHS), desc="Epochs"):

        model.train()

        # prepare batch queue/list for this epoch
        if method in ("step", "swap"):
            batch_list = [
                [X_batch, y_batch, batch_idx, uid, False]  # [data, data, idx, uid, deferred], where deferred=False means hasn't been pushed back
                for uid, (X_batch, y_batch, batch_idx) in enumerate(train_loader)
            ]
            n_batches = len(batch_list)
            pos = 0
        else:
            batch_queue = deque(
                (X_batch, y_batch, batch_idx, uid)
                for uid, (X_batch, y_batch, batch_idx) in enumerate(train_loader)
            )
            consecutive_skips = 0
            total_remaining = len(batch_queue)
            scan_limit = total_remaining if cfg.SCAN_PATIENCE is None else min(total_remaining, cfg.SCAN_PATIENCE)
            skip_records = {}  # {uid: conflict_score}

        while True: # train all batches in this epoch

            # get next batch
            if method in ("step", "swap"):
                if pos >= n_batches:
                    break
                X_batch, y_batch, batch_idx, uid, deferred = batch_list[pos]
            else:
                if not batch_queue:
                    break
                X_batch, y_batch, batch_idx, uid = batch_queue.popleft()

            # forward, backward, stats
            X_batch, y_batch = X_batch.to(cfg.DEVICE), y_batch.to(cfg.DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            per_sample_grads = conflict_utils.compute_per_sample_grads_for_record(model, criterion, X_batch, y_batch)
            flat_grads = conflict_utils.get_flat_grads(per_sample_grads)
            param_grads = conflict_utils.get_param_grads(per_sample_grads)
            layer_grads = conflict_utils.get_layer_grads(per_sample_grads)
            layer_names = list(layer_grads.keys())
            param_names = list(param_grads.keys())
            stats = conflict_utils.get_stats(flat_grads, param_grads, layer_grads)

            # determine if qualified
            if harmful:
                conflict_score = conflict_utils.compute_harmful_ratio(
                    stats["mean_dot_flat"], batch_idx, step_train_losses, sample_harm_history
                )
            else:
                neg_count = sum(1 for d in stats["mean_dot_flat"] if d < 0)
                conflict_score = neg_count / len(stats["mean_dot_flat"]) if stats["mean_dot_flat"] else 0.0

            is_qualified = conflict_score <= cfg.CONFLICT_THRESHOLD
            if method == "step" and deferred:
                is_qualified = True

            if is_qualified:
                loss.backward()
                optimizer.step()
                step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, loss.item(), step_idx, step_sample_idx, batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats)

                if harmful:
                    conflict_utils.update_harm_history(
                        stats["mean_dot_flat"], batch_idx, step_train_losses, sample_harm_history
                    )

                if method == "step":
                    pos += 1
                else:
                    consecutive_skips = 0
                    skip_records.clear()
                    total_remaining = len(batch_queue)
                    scan_limit = total_remaining if cfg.SCAN_PATIENCE is None else min(total_remaining, cfg.SCAN_PATIENCE)

            else:
                if method == "queue":
                    skip_records[uid] = conflict_score
                    batch_queue.append((X_batch, y_batch, batch_idx, uid))
                    consecutive_skips += 1

                    if consecutive_skips >= scan_limit:
                        min_uid = min(skip_records, key=skip_records.get)
                        for _ in range(len(batch_queue)):
                            cand = batch_queue.popleft()
                            if cand[3] == min_uid:
                                forced_X, forced_y, forced_idx = cand[0], cand[1], cand[2]
                                break
                            batch_queue.append(cand)

                        forced_X, forced_y = forced_X.to(cfg.DEVICE), forced_y.to(cfg.DEVICE)
                        optimizer.zero_grad()
                        pred_forced = model(forced_X)
                        loss_forced = criterion(pred_forced, forced_y)

                        per_sample_grads_forced = conflict_utils.compute_per_sample_grads_for_record(model, criterion, forced_X, forced_y)
                        flat_grads_forced = conflict_utils.get_flat_grads(per_sample_grads_forced)
                        param_grads_forced = conflict_utils.get_param_grads(per_sample_grads_forced)
                        layer_grads_forced = conflict_utils.get_layer_grads(per_sample_grads_forced)
                        stats_forced = conflict_utils.get_stats(flat_grads_forced, param_grads_forced, layer_grads_forced)

                        loss_forced.backward()
                        optimizer.step()

                        step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, loss_forced.item(), step_idx, step_sample_idx, forced_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats_forced)

                        if harmful:
                            conflict_utils.update_harm_history(
                                stats_forced["mean_dot_flat"], forced_idx, step_train_losses, sample_harm_history
                            )

                        consecutive_skips = 0
                        skip_records.clear()
                        total_remaining = len(batch_queue)
                        scan_limit = total_remaining if cfg.SCAN_PATIENCE is None else min(total_remaining, cfg.SCAN_PATIENCE)

                elif method == "swap":
                    scan_end = n_batches if cfg.SCAN_PATIENCE is None else min(pos + 1 + cfg.SCAN_PATIENCE, n_batches)
                    candidates = {}
                    found_idx = None

                    for j in range(pos + 1, scan_end):
                        cX, cy, c_batch_idx, c_uid, c_deferred = batch_list[j]
                        cX, cy = cX.to(cfg.DEVICE), cy.to(cfg.DEVICE)
                        optimizer.zero_grad()
                        pred_c = model(cX)
                        loss_c = criterion(pred_c, cy)

                        per_sample_grads_c = conflict_utils.compute_per_sample_grads_for_record(model, criterion, cX, cy)
                        flat_grads_c = conflict_utils.get_flat_grads(per_sample_grads_c)
                        param_grads_c = conflict_utils.get_param_grads(per_sample_grads_c)
                        layer_grads_c = conflict_utils.get_layer_grads(per_sample_grads_c)
                        stats_c = conflict_utils.get_stats(flat_grads_c, param_grads_c, layer_grads_c)

                        if harmful:
                            conflict_score_c = conflict_utils.compute_harmful_ratio(
                                stats_c["mean_dot_flat"], c_batch_idx, step_train_losses, sample_harm_history
                            )
                        else:
                            conflict_score_c = np.mean([d for d in stats_c["mean_dot_flat"] if d < 0]) if stats_c["mean_dot_flat"] else 0.0

                        candidates[j] = (conflict_score_c, cX, cy, loss_c, stats_c, c_batch_idx)
                        if conflict_score_c <= cfg.CONFLICT_THRESHOLD:
                            found_idx = j
                            break

                    if found_idx is not None:
                        swap_idx = found_idx
                    elif candidates:
                        swap_idx = min(candidates, key=lambda k: candidates[k][0])
                    else:
                        swap_idx = None

                    if swap_idx is not None:
                        c_score, cX, cy, c_loss, c_stats, c_batch_idx = candidates[swap_idx]
                        batch_list[pos], batch_list[swap_idx] = batch_list[swap_idx], batch_list[pos]
                        c_loss.backward()
                        optimizer.step()

                        step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, c_loss.item(), step_idx, step_sample_idx, c_batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, c_stats)

                        if harmful:
                            conflict_utils.update_harm_history(
                                c_stats["mean_dot_flat"], c_batch_idx, step_train_losses, sample_harm_history
                            )

                        pos += 1
                    else:
                        loss.backward()
                        optimizer.step()

                        step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param = train_utils.step_recorder(step_train_losses, loss.item(), step_idx, step_sample_idx, batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats)

                        if harmful:
                            conflict_utils.update_harm_history(
                                stats["mean_dot_flat"], batch_idx, step_train_losses, sample_harm_history
                            )

                        pos += 1

                elif method == "step":
                    insert_pos = min(pos + cfg.REORDER_PUSH_BACK, n_batches - 1)
                    item = batch_list.pop(pos)
                    item[4] = True  # mark as deferred
                    batch_list.insert(insert_pos, item)

        # eval
        val_loss = train_utils.get_val_loss(model, val_loader, criterion)
        scheduler.step(val_loss)
        epoch_val_losses, epoch_boundaries = train_utils.epoch_recorder(epoch_val_losses, val_loss, epoch_boundaries, step_idx)

        # early stop
        should_stop, best_val_loss, patience_counter, best_state = train_utils.check_early_stop(val_loss, best_val_loss, patience_counter, model, best_state)
        if should_stop:
            print(f"Early stop at epoch {epoch+1}")
            break

    os.makedirs(f"{cfg.OUTPUT_DIR}", exist_ok=True)
    np.savez(f"{cfg.OUTPUT_DIR}/conflict.npz", 
             step_sample_idx=np.array(step_sample_idx, dtype=object),
             layer_names=np.array(layer_names),
             param_names=np.array(param_names),
             step_sample_norm_flat=np.array(step_sample_norm_flat, dtype=object),
             step_sample_norm_layer=np.array(step_sample_norm_layer, dtype=object),
             step_sample_norm_param=np.array(step_sample_norm_param, dtype=object),
             step_mean_dot_flat=np.array(step_mean_dot_flat, dtype=object),
             step_mean_dot_layer=np.array(step_mean_dot_layer, dtype=object),
             step_mean_dot_param=np.array(step_mean_dot_param, dtype=object),
             step_pairwise_dot_flat=np.array(step_pairwise_dot_flat, dtype=object),
             step_pairwise_dot_layer=np.array(step_pairwise_dot_layer, dtype=object),
             step_pairwise_dot_param=np.array(step_pairwise_dot_param, dtype=object))
    np.savez(f"{cfg.OUTPUT_DIR}/loss.npz", 
             epoch_val_loss=epoch_val_losses,
             step_train_loss=step_train_losses,
             epoch_boundaries=epoch_boundaries)

    # test
    train_utils.test(model, best_state, test_loader, scaler)