import math, itertools, warnings
from collections import defaultdict
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import Counter
from collections import deque, defaultdict
import random
from torch.func import functional_call, grad, vmap
import config as cfg
import torch
from itertools import combinations
from collections import defaultdict
import numpy as np

def compute_per_sample_grads_for_record(model, criterion, X_batch, y_batch): # {param_name:[B, *param_shape], ...}
    model.eval() # 关掉dropout，减少噪声和随即影响
    params = dict(model.named_parameters())
    def compute_loss(params, x, y):
        pred = functional_call(model, params, (x.unsqueeze(0),))
        return criterion(pred, y.unsqueeze(0))
    grad_fn = grad(compute_loss)
    per_sample_grads = vmap( # from tarch.func
        grad_fn,
        in_dims=(None, 0, 0),
        randomness='different', # different, same
    )(params, X_batch, y_batch)
    model.train()
    return per_sample_grads

def compute_per_sample_grads_for_calc(model, criterion, X_batch, y_batch): # {param_name:[B, *param_shape], ...}
    model.eval()
    params = dict(model.named_parameters())
    def compute_loss(params, x, y):
        pred = functional_call(model, params, (x.unsqueeze(0),))
        return criterion(pred, y.unsqueeze(0))
    grad_fn = grad(compute_loss)
    per_sample_grads = vmap( # from tarch.func
        grad_fn,
        in_dims=(None, 0, 0),
        randomness='different', # different, same
    )(params, X_batch, y_batch)
    model.train()
    return per_sample_grads

def get_flat_grads(per_sample_grads): # [B, 1-dim]
    B = next(iter(per_sample_grads.values())).shape[0]
    return torch.cat([g.view(B, -1) for g in per_sample_grads.values()], dim=1)

def get_param_grads(per_sample_grads): # {param_name:[B, 1-dim], ...}
    return {n: g.view(g.shape[0], -1) for n, g in per_sample_grads.items()}

def get_layer_grads(per_sample_grads): # {layer_name:[B, 1-dim]...}
    layer_dict = defaultdict(list)
    for name, g in per_sample_grads.items():
        layer = ".".join(name.split(".")[:-1]) or name
        layer_dict[layer].append(g.view(g.shape[0], -1))
    return {k: torch.cat(v, dim=1) for k, v in layer_dict.items()}

def get_dot(a, b):
    a, b = a.float(), b.float()
    dot  = (a * b).sum().item()
    return dot

def get_norm(a):
    norm = a.norm().item()
    return norm

def get_stats(flat_grads, param_grads, layer_grads):
    B = flat_grads.shape[0]
    param_names = list(param_grads.keys())
    layer_names = list(layer_grads.keys())
    
    # norm
    sample_norm_flat = [get_norm(flat_grads[i]) for i in range(B)]
    sample_norm_param = [[get_norm(param_grads[n][i]) for n in param_names] for i in range(B)]
    sample_norm_layer = [[get_norm(layer_grads[n][i]) for n in layer_names] for i in range(B)]
    
    # mean
    mean_flat_sum = flat_grads.sum(0)
    mean_layer_sum = {n: layer_grads[n].sum(0) for n in layer_names}
    mean_param_sum = {n: param_grads[n].sum(0) for n in param_names}
    
    mean_dot_flat = []
    mean_dot_layer = []
    mean_dot_param = []
    for i in range(B):
        loo_flat = (mean_flat_sum - flat_grads[i]) / (B - 1)
        mean_dot_flat.append(get_dot(flat_grads[i], loo_flat))
        
        loo_layer = {n: (mean_layer_sum[n] - layer_grads[n][i]) / (B - 1) for n in layer_names}
        mean_dot_layer.append([get_dot(layer_grads[n][i], loo_layer[n]) for n in layer_names])
        
        loo_param = {n: (mean_param_sum[n] - param_grads[n][i]) / (B - 1) for n in param_names}
        mean_dot_param.append([get_dot(param_grads[n][i], loo_param[n]) for n in param_names])
    
    # pairwise
    pairs = list(combinations(range(B), 2))
    pairwise_dot_flat = []
    pairwise_dot_layer = []
    pairwise_dot_param = []
    for i, j in pairs:
        pairwise_dot_flat.append(get_dot(flat_grads[i], flat_grads[j]))
        pairwise_dot_layer.append([get_dot(layer_grads[n][i], layer_grads[n][j]) for n in layer_names])
        pairwise_dot_param.append([get_dot(param_grads[n][i], param_grads[n][j]) for n in param_names])
    
    return {
        "sample_norm_flat": sample_norm_flat,
        "sample_norm_layer": sample_norm_layer,
        "sample_norm_param": sample_norm_param,
        "mean_dot_flat": mean_dot_flat,
        "mean_dot_layer": mean_dot_layer,
        "mean_dot_param": mean_dot_param,
        "pairwise_dot_flat": pairwise_dot_flat,
        "pairwise_dot_layer": pairwise_dot_layer,
        "pairwise_dot_param": pairwise_dot_param,
        "layer_names": layer_names,
        "param_names": param_names,
    }

def get_param_groups_by_level(param_names, level): # for pcgrad and other gradient_alignment methods, to split gradient into different levels and recover
    if level == "flat":
        return {"all": list(param_names)}
    elif level == "param":
        return {n: [n] for n in param_names}
    elif level == "layer":
        groups = defaultdict(list)
        for n in param_names:
            layer = ".".join(n.split(".")[:-1]) or n
            groups[layer].append(n)
        return dict(groups)

def pcgrad(per_sample_grads, pair_mask, return_pairs=False):
    param_names = list(per_sample_grads.keys())
    shapes = {n: per_sample_grads[n].shape[1:] for n in param_names}
    B = per_sample_grads[param_names[0]].shape[0]

    param_flat_orig = {n: per_sample_grads[n].detach().reshape(B, -1) for n in param_names}
    param_flat_new = {n: param_flat_orig[n].clone() for n in param_names}

    groups = get_param_groups_by_level(param_names, cfg.CONFLICT_LEVEL)
    triggered = set()   # batch内局部下标 (i, j)，i<j

    # the two functions below are for speeding up
    def get_dot(a, b):
        return (a.float() * b.float()).sum()

    def project(g, ref):
        # cos<0映射
        dot = get_dot(g, ref)
        norm_sq = get_dot(ref, ref) + 1e-12
        coef = dot.clamp(max=0) / norm_sq
        return g - coef.to(g.dtype) * ref

    def project1(g, ref, thr=-0.5):
        # cos<特定值映射
        """
        g   : 当前梯度
        ref : 参考梯度
        thr : 触发阈值（cos 小于它才会调整），例如 -0.5
        """
        dot = get_dot(g, ref)
        ref_sq = get_dot(ref, ref) + 1e-12
        g_sq = get_dot(g, g) + 1e-12
        cos = dot / (ref_sq * g_sq).sqrt()          # cos = dot / (|g|·|ref|)

        coef = torch.where(cos < thr, dot / ref_sq, torch.zeros_like(dot))
        return g - coef.to(g.dtype) * ref

    def project2(g, ref, thr=0, k=0, eps=1e-12):
        # 软投影
        """
        k   : 压缩力度，k >= 0
        k = 0：完全不压缩，输出等于输入，相当于没有这个函数
        k → ∞：所有低于 thr 的输入都被拉到刚好 cos = thr，相当于"硬投影到边界"）
        """
        dot = get_dot(g, ref)
        g_sq = get_dot(g, g)
        r_norm = (get_dot(ref, ref) + eps).sqrt()
        g_norm = (g_sq + eps).sqrt()

        # 1) 当前夹角的 cos
        cos = dot / (g_norm * r_norm)

        # 2) d = cos 比 thr 低了多少（没低于 thr 就是 0，代表"不用管"）
        d = (thr - cos).clamp(min=0)

        # 3) 算目标 cos：低于 thr 的部分 d 被压成 d/(1+k*d)，其余不变
        #    化简后等价于：cos_out = cos + k*d^2 / (1 + k*d)
        cos_out = cos + k * d * d / (1 + k * d)

        # 4) 把 g 拆成两部分：
        #    a = g 沿 ref 方向的长度（cos<0 时为负）
        #    p = g 垂直于 ref 的长度（这部分我们不动）
        a = dot / r_norm
        p = (g_sq - a * a).clamp(min=0).sqrt()

        # 5) 要让夹角的 cos 变成 cos_out，沿 ref 的分量应该变成 a_new
        sin_out = (1 - cos_out ** 2).clamp(min=eps).sqrt()
        a_new = p * cos_out / sin_out

        # 6) 需要减掉多少个 ref 才能从 a 变到 a_new
        #    cos >= thr 的样本不动，所以 coef 直接设 0
        coef = torch.where(d > 0, (a - a_new) / r_norm, torch.zeros_like(dot))

        return g - coef.to(g.dtype) * ref, (d > 0)
    
    for group_names in groups.values():
        group_orig = torch.cat([param_flat_orig[n] for n in group_names], dim=1)
        group_new = group_orig.clone() 

        if cfg.CONFLICT_UNIT == "mean" and B > 1:
            sum_g = group_orig.sum(0)
            for i in range(B):
                loo_mean = (sum_g - group_orig[i]) / (B - 1)
                group_new[i], _ = project2(group_new[i], loo_mean) # for speeding up
                #dot = get_dot(group_new[i], loo_mean)
                #group_new[i] = project(group_new[i], loo_mean, dot)

        elif cfg.CONFLICT_UNIT == "pairwise" and B > 1:
            for i in range(B):
                others = [j for j in range(B) if j != i]
                
                #random.shuffle(others)           
                #for j in others:
                #    group_new[i] = project(group_new[i], group_orig[j]) # for speeding up
                
                # choose from others
                #chosen = random.sample(others, 7)
                chosen = pair_mask[i].nonzero().flatten().tolist()
                random.shuffle(others)
                flags=[]
                for j in chosen:
                    group_new[i], trig = project2(group_new[i], group_orig[j])
                    flags.append(trig)
                if flags:
                    for j, t in zip(chosen, torch.stack(flags).tolist()):   # 每个i只同步一次GPU
                        if t:
                            triggered.add((min(i, j), max(i, j)))

        offset = 0
        for n in group_names:
            numel = param_flat_orig[n].shape[1]
            param_flat_new[n] = group_new[:, offset:offset + numel]
            offset += numel

    out = {n: param_flat_new[n].reshape(B, *shapes[n]) for n in param_names}
    if return_pairs:
        return out, sorted(triggered)
    return out

def gradops(per_sample_grads, alpha=0.0, eps=1e-8):
    # alpha: positive to leading gradient

    param_names = list(per_sample_grads.keys())
    shapes = {n: per_sample_grads[n].shape[1:] for n in param_names}
    B = per_sample_grads[param_names[0]].shape[0]
    param_flat_orig = {n: per_sample_grads[n].detach().view(B, -1) for n in param_names}
    param_flat_new = {n: param_flat_orig[n].clone() for n in param_names}
    if B < 2:
        return {n: param_flat_orig[n].view(B, *shapes[n]) for n in param_names}

    groups = get_param_groups_by_level(param_names, cfg.CONFLICT_LEVEL)

    def proj_vec(v, u):
        # project v to u
        norm_sq = (u * u).sum() + eps
        return (v * u).sum() / norm_sq * u

    for group_names in groups.values():
        group_orig = torch.cat([param_flat_orig[n] for n in group_names], dim=1)
        group_deconf = group_orig.clone()

        for i in range(B):
            others_idx = [j for j in range(B) if j != i]
            has_conflict = any(
                get_dot(group_orig[i], group_orig[j]) < 0 for j in others_idx
            )
            if not has_conflict:
                continue

            # build orthogonal basis
            basis = []
            for j in others_idx:
                u = group_orig[j].clone()
                for b in basis:
                    u = u - proj_vec(u, b)
                if (u * u).sum() > eps:
                    basis.append(u)

            g_i_proj = group_orig[i].clone()
            for u in basis:
                g_i_proj = g_i_proj - proj_vec(g_i_proj, u)
            group_deconf[i] = g_i_proj

        norms_deconf = (group_deconf ** 2).sum(dim=1)
        if torch.all(norms_deconf < 1e-10): # use original gradient if the deconflicted gradient is too small
            group_new = group_orig
        elif alpha == 0.0:
            group_new = group_deconf
        else:
            G_prime = group_deconf.sum(dim=0)
            g_norms = group_orig.norm(dim=1) + eps          
            R = (group_orig @ G_prime) / g_norms             
            R_mean = R.mean() + eps
            r = R / R_mean                                  
            r_pow = r.clamp(min=eps) ** alpha               
            w = r_pow / (r_pow.mean() + eps)                 
            group_new = group_deconf * w.unsqueeze(1)        

        offset = 0
        for n in group_names:
            numel = param_flat_orig[n].shape[1]
            param_flat_new[n] = group_new[:, offset:offset + numel]
            offset += numel

    return {n: param_flat_new[n].view(B, *shapes[n]) for n in param_names}

def apply_aligned_grads(model, aligned_grads):
    named_params = dict(model.named_parameters())
    for name, g in aligned_grads.items():
        mean_g = g.mean(0)
        if named_params[name].grad is None:
            named_params[name].grad = mean_g.clone()
        else:
            named_params[name].grad.copy_(mean_g)

def pcgrad_harmful(per_sample_grads, batch_idx, harm_history_dict): # pcgrad that only project gradients of samples that is labeled harmful
    param_names = list(per_sample_grads.keys())
    shapes = {n: per_sample_grads[n].shape[1:] for n in param_names}
    B = per_sample_grads[param_names[0]].shape[0]

    param_flat_orig = {n: per_sample_grads[n].detach().view(B, -1) for n in param_names}
    param_flat_new = {n: param_flat_orig[n].clone() for n in param_names}

    idx_list = batch_idx.tolist()
    harmful_flags = [] # [True, False, ...]
    for i in range(B):
        hist = harm_history_dict[idx_list[i]]
        hist_used = hist[-cfg.LOOK_BACK:] if cfg.LOOK_BACK is not None else hist
        harmful_flags.append(len(hist_used) > 0 and np.mean(hist_used) > 0)

    def project(g, ref):
        dot = (g * ref).sum()
        norm_sq = (ref * ref).sum() + 1e-12
        if dot < 0:
            return g - (dot / norm_sq) * ref
        return g

    groups = get_param_groups_by_level(param_names, cfg.CONFLICT_LEVEL)

    for group_names in groups.values():
        group_orig = torch.cat([param_flat_orig[n] for n in group_names], dim=1)
        group_new = torch.cat([param_flat_new[n] for n in group_names], dim=1)

        if cfg.CONFLICT_UNIT == "mean":
            sum_g = group_orig.sum(0)
            for i in range(B):
                loo_mean = (sum_g - group_orig[i]) / (B - 1)
                dot = get_dot(group_orig[i], loo_mean)
                if dot < 0 and harmful_flags[i]:
                    group_new[i] = project(group_new[i], loo_mean)

        elif cfg.CONFLICT_UNIT == "pairwise":
            for i, j in itertools.combinations(range(B), 2):
                dot = get_dot(group_orig[i], group_orig[j])
                if dot < 0:
                    if harmful_flags[i]:
                        group_new[i] = project(group_new[i], group_orig[j])
                    if harmful_flags[j]:
                        group_new[j] = project(group_new[j], group_orig[i])

        offset = 0
        for n in group_names:
            numel = param_flat_orig[n].shape[1]
            param_flat_new[n] = group_new[:, offset:offset + numel]
            offset += numel

    return {n: param_flat_new[n].view(B, *shapes[n]) for n in param_names}

def update_harm_history(mean_dot_flat, batch_idx_tensor, step_train_losses, harm_history_dict): # sample's loss delta history when it takes part in a gradient conflict
    """
        mean_dot_flat: list[float]
        batch_idx_tensor: tensor[B]，sample_global_idx in current batch
        step_train_losses: list[float]
        harm_history_dict: {sample_global_idx, loss delta}
    """
    if len(step_train_losses) - 1 - cfg.LOSS_DELTA_STEPS < 0:
        return
    
    target_step = len(step_train_losses) - 1
    delta = step_train_losses[target_step] - np.mean(step_train_losses[max(0, target_step - cfg.LOSS_DELTA_STEPS): target_step])
    idx_list = batch_idx_tensor.tolist()
    for local_i, dot_val in enumerate(mean_dot_flat):
        if dot_val < 0:
            global_idx = idx_list[local_i]
            harm_history_dict[global_idx].append(delta)

def compute_harmful_ratio(mean_dot_flat, batch_idx_tensor, step_train_losses, harm_history_dict):
    """
    计算当前 batch 的有害冲突比例
    
    Args:
        mean_dot_flat: list[float]，每个样本的 mean-dot 值
        batch_idx_tensor: tensor[B]，当前 batch 中每个样本的全局索引
        step_train_losses: list，所有 step 的训练 loss
        harm_history_dict: defaultdict(list)，每个样本的历史 loss delta 列表
    
    Returns:
        float: 有害冲突比例（0~1）
    """
    if len(step_train_losses) - 1 - cfg.LOSS_DELTA_STEPS < 0:
        return 0.0
    
    target_step = len(step_train_losses) - 1
    delta = step_train_losses[target_step] - np.mean(
        step_train_losses[max(0, target_step - cfg.LOSS_DELTA_STEPS): target_step]
    )
    
    idx_list = batch_idx_tensor.tolist()
    harmful_count = 0
    total_conflicts = 0
    
    for local_i, dot_val in enumerate(mean_dot_flat):
        if dot_val < 0:
            total_conflicts += 1
            global_idx = idx_list[local_i]
            hist = harm_history_dict[global_idx]
            hist_used = hist[-cfg.LOOK_BACK:] if cfg.LOOK_BACK is not None else hist
            is_harmful = len(hist_used) > 0 and np.mean(hist_used) > 0
            if is_harmful:
                harmful_count += 1
                harm_history_dict[global_idx].append(delta)
    
    return harmful_count / total_conflicts if total_conflicts > 0 else 0.0

def sim_and_norm_ratio(per_sample_grads, aligned_grads):
    old_vec = torch.cat([g.detach().float().mean(dim=0).flatten() for g in per_sample_grads.values()])
    new_vec = torch.cat([aligned_grads[n].detach().float().mean(dim=0).flatten() for n in per_sample_grads.keys()])
    sim = torch.nn.functional.cosine_similarity(old_vec, new_vec, dim=0).item()
    ratio = (new_vec.norm() / (old_vec.norm() + 1e-12)).item()
    return sim, ratio

def build_pair_mask(extreme):                       # extreme: (B, C) bool
    mask = (extreme[:, None, :] != extreme[None, :, :]).any(-1)   # 任一协变量上一极端一正常
    mask.fill_diagonal_(False)
    return mask                                     # (B, B)，对称

def group_by_label(per_sample_grads, labels):
    """
    per_sample_grads: {name: (B, ...)}
    labels: (B, C) bool，每行是一个样本的标签向量
    返回: group_grads {name: (G, ...)}，inverse (B,) 每个样本所属组，counts (G,)
    """
    names = list(per_sample_grads.keys())
    B = per_sample_grads[names[0]].shape[0]
    device = per_sample_grads[names[0]].device

    # 标签向量完全相同 -> 同一组
    _, inverse = torch.unique(labels.int(), dim=0, return_inverse=True)
    inverse = inverse.to(device)
    G = int(inverse.max().item()) + 1
    counts = torch.bincount(inverse, minlength=G)

    group_grads = {}
    for n in names:
        g = per_sample_grads[n].detach()
        flat = g.reshape(B, -1)
        out = torch.zeros(G, flat.shape[1], dtype=flat.dtype, device=device)
        out.index_add_(0, inverse, flat)
        out = out / counts[:, None].to(out.dtype)          # 组内均值 = minibatch 梯度
        group_grads[n] = out.reshape(G, *g.shape[1:])
    return group_grads, inverse, counts

def ungroup_grads(group_grads, inverse):
    """把 (G, ...) 的组梯度按样本所属组复制回 (B, ...)。
    这样下游对 dim=0 求 mean 时，等价于按组大小加权的组梯度平均。"""
    return {n: g[inverse] for n, g in group_grads.items()}

def group_pairs_to_sample_pairs(group_pairs, inverse):
    """requeue 用：把触发的 (组a, 组b) 展开成样本对 (i, j), i<j"""
    out = set()
    for a, b in group_pairs:
        ia = (inverse == a).nonzero().flatten().tolist()
        ib = (inverse == b).nonzero().flatten().tolist()
        for i in ia:
            for j in ib:
                out.add((min(i, j), max(i, j)))
    return sorted(out)

