import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import config as cfg
import os
import random
from collections import defaultdict

def reproducible_processing(): # turn off randomness
    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    random.seed(cfg.SEED)
    torch.cuda.manual_seed_all(cfg.SEED)

def ts_initializing(): # preprocess data, initialize model, optimizer and others, for this specific time series task
    df_train = pd.read_csv(cfg.TRAIN_PATH, parse_dates=[cfg.TIMESTAMP_COL])
    df_val   = pd.read_csv(cfg.VAL_PATH,   parse_dates=[cfg.TIMESTAMP_COL])
    df_test  = pd.read_csv(cfg.TEST_PATH,  parse_dates=[cfg.TIMESTAMP_COL])

    scaler = StandardScaler()
    train_vals = scaler.fit_transform(df_train[[cfg.TARGET_COL]]).flatten() 
    val_vals   = scaler.transform(df_val[[cfg.TARGET_COL]]).flatten()
    test_vals  = scaler.transform(df_test[[cfg.TARGET_COL]]).flatten()

    class TimeSeriesDataset(Dataset):
        def __init__(self, series: np.ndarray):
            self.X, self.y = [], []
            for start in range(0, len(series) - cfg.INPUT_LEN - cfg.PRED_LEN + 1, cfg.STRIDE):
                self.X.append(series[start : start + cfg.INPUT_LEN])
                self.y.append(series[start + cfg.INPUT_LEN : start + cfg.INPUT_LEN + cfg.PRED_LEN])
            self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
            self.y = torch.tensor(np.array(self.y), dtype=torch.float32)
            self.cov_extreme = None 
            self.use_flag = False
        def __len__(self):  return len(self.X)
        #def __getitem__(self, idx): return self.X[idx], self.y[idx], idx
        
        # for flag
        def __getitem__(self, idx):
            x = self.X[idx]
            if self.use_flag:
                x = torch.cat([x, self.cov_extreme[idx]])
            return x, self.y[idx], idx

    train_ds = TimeSeriesDataset(train_vals)
    val_ds   = TimeSeriesDataset(val_vals)
    test_ds  = TimeSeriesDataset(test_vals)

    # extreme label for every windows, in every conv cols
    def window_feature(df, col):
        v = df[col].values
        return np.array([v[s:s + cfg.INPUT_LEN].mean()
                        for s in range(0, len(v) - cfg.INPUT_LEN - cfg.PRED_LEN + 1, cfg.STRIDE)])

    # use only trainset to calculate flags
    thresholds = {}
    for col in cfg.COV_COLS:
        feat = window_feature(df_train, col)
        thresholds[col] = np.quantile(feat, [cfg.EXTREME_Q[0], 1 - cfg.EXTREME_Q[1]])
    
    def make_flags(df):
        flags = []
        for col in cfg.COV_COLS:
            lo, hi = thresholds[col]
            feat = window_feature(df, col)
            flags.append((feat <= lo) | (feat >= hi))
        return torch.tensor(np.stack(flags, axis=1), dtype=torch.float32)  # (N, C)

    train_ds.cov_extreme = make_flags(df_train)  

    # for normal_flag only
    val_ds.cov_extreme   = make_flags(df_val)
    test_ds.cov_extreme  = make_flags(df_test)
    for ds in (train_ds, val_ds, test_ds):
        ds.use_flag = cfg.USE_FLAG_INPUT 

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            in_dim = cfg.INPUT_LEN + (len(cfg.COV_COLS) if cfg.USE_FLAG_INPUT else 0)
            self.net = nn.Sequential(
                nn.Linear(in_dim, cfg.MLP_HIDDEN_DIM_1),
                nn.ReLU(),
                #nn.Dropout(cfg.MLP_DROPOUT),
                nn.Linear(cfg.MLP_HIDDEN_DIM_1, cfg.MLP_HIDDEN_DIM_2),
                nn.ReLU(),
                #nn.Dropout(cfg.MLP_DROPOUT),
                nn.Linear(cfg.MLP_HIDDEN_DIM_2, cfg.PRED_LEN),
            )
        def forward(self, x):
            return self.net(x) 

    model = MLP().to(cfg.DEVICE)
    criterion  = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.BATCH_SIZE, shuffle=False)
    optimizer  = torch.optim.Adam(model.parameters(), lr=cfg.LR)
    #optimizer = torch.optim.SGD(model.parameters(), lr=cfg.LR)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE, min_lr=cfg.MIN_LR)

    return train_loader, val_loader, test_loader, model, criterion, optimizer, scheduler, scaler

def get_val_loss(model, val_loader, criterion):
    model.eval()
    val_losses = []
    with torch.no_grad():
        for X_b, y_b, _ in val_loader:
            X_b, y_b = X_b.to(cfg.DEVICE), y_b.to(cfg.DEVICE)
            val_losses.append(criterion(model(X_b), y_b).item())
    val_loss = float(np.mean(val_losses))
    return val_loss

def check_early_stop(val_loss, best_val_loss, patience_counter, model, best_state):
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        return False, best_val_loss, patience_counter, best_state
    else:
        patience_counter += 1
        if patience_counter >= cfg.PATIENCE:
            return True, best_val_loss, patience_counter, best_state
        else:
            return False, best_val_loss, patience_counter, best_state

def test(model, best_state, test_loader, scaler):
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_b, y_b, _ in test_loader:
            p = model(X_b.to(cfg.DEVICE)).cpu().numpy()
            all_preds.append(p)
            all_targets.append(y_b.numpy())

    all_preds   = np.concatenate(all_preds)    
    all_targets = np.concatenate(all_targets)
    test_mae = np.mean(np.abs(all_preds - all_targets))
    test_mse = np.mean((all_preds - all_targets) ** 2)
    print(f"Normalized Results：  MAE={test_mae:.4f}  MSE={test_mse:.4f}")

    all_preds_inv   = scaler.inverse_transform(all_preds)
    all_targets_inv = scaler.inverse_transform(all_targets)
    test_mae_inv = np.mean(np.abs(all_preds_inv - all_targets_inv))
    test_mse_inv = np.mean((all_preds_inv - all_targets_inv) ** 2)
    print(f"Inverse-Normalized Results：  MAE={test_mae_inv:.4f}  MSE={test_mse_inv:.4f}")

    os.makedirs(f"{cfg.OUTPUT_DIR}", exist_ok=True)
    np.savez(f"{cfg.OUTPUT_DIR}/test.npz", 
             pred=all_preds,            # normalized preds, shape:(test_sample_count, pred_len)
             true=all_targets,          # normalized trues/targets
             pred_inv=all_preds_inv,    # inverse-normalized preds
             true_inv=all_targets_inv   # inverse-normalized trues/targets
             )

def step_recorder(step_train_losses, loss, step_idx, step_sample_idx, batch_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param, stats):
    step_train_losses.append(loss)
    step_idx += 1
    step_sample_idx.append(batch_idx)
    step_sample_norm_flat.append(stats["sample_norm_flat"])
    step_sample_norm_layer.append(stats["sample_norm_layer"])
    step_sample_norm_param.append(stats["sample_norm_param"])
    step_mean_dot_flat.append(stats["mean_dot_flat"])
    step_mean_dot_layer.append(stats["mean_dot_layer"])
    step_mean_dot_param.append(stats["mean_dot_param"])
    step_pairwise_dot_flat.append(stats["pairwise_dot_flat"])
    step_pairwise_dot_layer.append(stats["pairwise_dot_layer"])
    step_pairwise_dot_param.append(stats["pairwise_dot_param"])
    return step_train_losses, step_idx, step_sample_idx, step_sample_norm_flat, step_sample_norm_layer, step_sample_norm_param, step_mean_dot_flat, step_mean_dot_layer, step_mean_dot_param, step_pairwise_dot_flat, step_pairwise_dot_layer, step_pairwise_dot_param

def epoch_recorder(epoch_val_losses, val_loss, epoch_boundaries, step_idx):
    epoch_val_losses.append(val_loss)
    epoch_boundaries.append(step_idx)
    return epoch_val_losses, epoch_boundaries

class RequeueBatches:
    """每个epoch手动维护batch列表，用while逐个取。
    对齐过的样本，以单个样本为单位放回尾端；每个样本每个epoch最多放回patience次。"""

    def __init__(self, ds, batch_size, patience):
        self.ds, self.bs, self.patience = ds, batch_size, patience
        self.n_requeue = 0          # 当前epoch放回的样本次数

    def __iter__(self):
        perm = torch.randperm(len(self.ds)).tolist()

        #self.batches = [perm[k:k + self.bs] for k in range(0, len(perm), self.bs)] # drop_last=False
        # drop_last=True
        n_full = len(perm) // self.bs
        self.batches = [perm[k * self.bs:(k + 1) * self.bs] for k in range(n_full)]
        
        self.sample_count = defaultdict(int)   # 每个样本本epoch被放回的次数
        self.n_requeue = 0
        self.p = 0

        while self.p < len(self.batches):
            idx_list = self.batches[self.p]
            self.p += 1
            batch_idx = torch.tensor(idx_list)
            X = self.ds.X[batch_idx]
            if self.ds.use_flag:
                X = torch.cat([X, self.ds.cov_extreme[batch_idx]], dim=1)
            y = self.ds.y[batch_idx]
            yield X, y, batch_idx

    def mask_exhausted(self, pair_mask, batch_idx):
        """次数已满的样本：整行整列抹掉，不再和任何样本对齐"""
        ids = batch_idx.tolist()
        full = torch.tensor([self.sample_count[g] >= self.patience for g in ids],
                            dtype=torch.bool, device=pair_mask.device)
        if not full.any():
            return pair_mask
        pm = pair_mask.clone()
        pm[full, :] = False
        pm[:, full] = False
        return pm

    def requeue(self, aligned_pairs, batch_idx):
        """aligned_pairs: pcgrad返回的batch内局部下标对。先拆成样本，再逐个放回。"""
        if self.patience <= 0:
            return
        ids = batch_idx.tolist()
        # 本batch中实际对齐过的样本（去重，保持顺序）
        samples = []
        for a, b in aligned_pairs:
            for g in (ids[a], ids[b]):
                if g not in samples:
                    samples.append(g)

        for g in samples:
            if self.sample_count[g] >= self.patience:   # 保险，正常已被mask抹掉
                continue
            self.sample_count[g] += 1
            self.n_requeue += 1

            tail = self.batches[-1]
            tail_unused = self.p < len(self.batches)    # 尾batch还没开始训练
            if tail_unused and len(tail) < self.bs and g not in tail:
                tail.append(g)
            else:
                self.batches.append([g])                # 开新batch，后面的样本继续填它
