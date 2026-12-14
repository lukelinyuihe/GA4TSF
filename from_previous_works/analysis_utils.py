import os
import glob
import numpy as np
from scipy import stats as sp_stats
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
import config as cfg
import matplotlib.colors as mcolors
import re

def get_npz_files(base_path):
    # ruturn list of all .npz file paths in base path
    files = glob.glob(os.path.join(base_path, "**", "*.npz"), recursive=True)
    files.sort(key=os.path.getmtime)
    print(f"Found {len(files)} .npz files in {base_path}")
    return files

def print_test_metrics(test_npz_path):
    # print normalized and inversed-normalized mae mse of a test.npz file

    data = np.load(test_npz_path)
    pred = data["pred"]
    true = data["true"]
    pred_inv = data["pred_inv"]
    true_inv = data["true_inv"]
    data.close()
    
    mae = np.mean(np.abs(pred - true))
    mse = np.mean((pred - true) ** 2)
    mae_inv = np.mean(np.abs(pred_inv - true_inv))
    mse_inv = np.mean((pred_inv - true_inv) ** 2)
    
    print(f"\n{'='*60}")
    print(f"File: {test_npz_path}")
    print(f"Normalized:   MAE={mae:.4f}  MSE={mse:.4f}")
    print(f"Inverse-Norm: MAE={mae_inv:.4f}  MSE={mse_inv:.4f}")
    print(f"{'='*60}")

def print_loss_summary(loss_npz_path):
    data = np.load(loss_npz_path)
    step_train_loss = data["step_train_loss"]
    data.close()
    
    nan_count = np.isnan(step_train_loss).sum()
    inf_count = np.isinf(step_train_loss).sum()
    
    max_loss = np.nanmax(step_train_loss)
    min_loss = np.nanmin(step_train_loss)
    mean_loss = np.nanmean(step_train_loss)
    std_loss = np.nanstd(step_train_loss)
    
    diff = np.diff(step_train_loss)
    up_count = (diff > 0).sum()
    down_count = (diff < 0).sum()
    
    print(f"\n{'='*60}")
    print(f"File: {loss_npz_path}")
    print(f"Total steps: {len(step_train_loss)}")
    print(f"NaN values: {nan_count}")
    print(f"Inf values: {inf_count}")
    print(f"Max loss: {max_loss:.6f}")
    print(f"Min loss: {min_loss:.6f}")
    print(f"Mean loss: {mean_loss:.6f}")
    print(f"Std loss: {std_loss:.6f}")
    print(f"Loss changes: Up={up_count}  Down={down_count}")
    print(f"{'='*60}")

def print_dot_stats(conflict_npz_path, phases=None):
    # phases: list of (start, end) tuple

    data = np.load(conflict_npz_path, allow_pickle=True)
    step_mean_dot_flat = data["step_pairwise_dot_flat"]
    data.close()
    
    total_steps = len(step_mean_dot_flat)
    
    def calc_dots(batch_dots_list):
        all_dots = []
        for batch_dots in batch_dots_list:
            if batch_dots:
                all_dots.extend([d for d in batch_dots if not np.isnan(d)])
        return np.array(all_dots) if all_dots else np.array([])
    
    def print_phase(batch_dots_list, phase_label):
        dots = calc_dots(batch_dots_list)
        print(f"\n--- {phase_label} ---")
        if len(dots) > 0:
            neg = dots[dots < 0]
            print(f"Total dot values: {len(dots)}")
            print(f"Mean dot (all): {np.mean(dots):.6f}")
            print(f"Mean dot (negative only): {np.mean(neg):.6f}" if len(neg) > 0 else "Mean dot (negative only): N/A")
            print(f"Negative dot count: {len(neg)} ({len(neg)/len(dots)*100:.2f}%)")
        else:
            print("No valid dot values")
    
    print(f"\n{'='*60}")
    print(f"File: {conflict_npz_path}")
    
    if phases is None:
        print_phase(step_mean_dot_flat, "All steps")
    else:
        for start, end in phases:
            if start >= total_steps or end > total_steps or start >= end:
                print(f"Warning: invalid phase ({start}, {end}), skipping")
                continue
            phase_steps = step_mean_dot_flat[start:end]
            print_phase(phase_steps, f"Steps {start}-{end-1}")
    
    print(f"{'='*60}")

def print_conflict_loss_correlation(loss_npz_path, conflict_npz_path, delta_window=10, phases=None):
    from statsmodels.tsa.stattools import grangercausalitytests
    
    loss_data = np.load(loss_npz_path)
    step_train_loss = loss_data["step_train_loss"]
    loss_data.close()
    
    conflict_data = np.load(conflict_npz_path, allow_pickle=True)
    step_mean_dot_flat = conflict_data["step_mean_dot_flat"]
    conflict_data.close()
    
    total_steps = len(step_mean_dot_flat)
    
    def analyze_phase(step_mean_dot_flat_phase, step_train_loss_phase, phase_label):
        conflict_count = []
        for batch_dots in step_mean_dot_flat_phase:
            if batch_dots:
                clean = [d for d in batch_dots if not np.isnan(d)]
                conflict_count.append(sum(1 for d in clean if d < 0))
            else:
                conflict_count.append(0)
        
        loss_delta = np.zeros_like(step_train_loss_phase)
        for i in range(delta_window, len(step_train_loss_phase)):
            loss_delta[i] = step_train_loss_phase[i] - np.mean(step_train_loss_phase[i-delta_window:i])
        
        conflict_trim = np.array(conflict_count[delta_window:])
        delta_trim = loss_delta[delta_window:]
        
        print(f"\n--- {phase_label} ---")
        if len(delta_trim) > 1:
            # Pearson / Spearman
            r_p, p_p = sp_stats.pearsonr(conflict_trim, delta_trim)
            r_s, p_s = sp_stats.spearmanr(conflict_trim, delta_trim)
            print(f"Steps analyzed: {len(delta_trim)}")
            print(f"Pearson correlation: r={r_p:.4f}, p={p_p:.4f} {'(significant)' if p_p < 0.05 else '(not significant)'}")
            print(f"Spearman correlation: r={r_s:.4f}, p={p_s:.4f} {'(significant)' if p_s < 0.05 else '(not significant)'}")
            
            # Granger causality (lag=1)
            try:
                data = np.column_stack([delta_trim, conflict_trim])
                result = grangercausalitytests(data, maxlag=1, verbose=False)
                res = result[1]
                f_val = res[0]['ssr_ftest'][0]
                p_val = res[0]['ssr_ftest'][1]
                sig = '✓' if p_val < 0.05 else '✗'
                print(f"Granger causality (lag=1): F={f_val:.4f}, p={p_val:.4f} {sig}")
            except Exception as e:
                print(f"Granger causality (lag=1): failed ({e})")
        else:
            print("Not enough steps for correlation analysis")
    
    print(f"\n{'='*60}")
    print(f"Loss file: {loss_npz_path}")
    print(f"Conflict file: {conflict_npz_path}")
    print(f"Delta window: {delta_window}")
    
    if phases is None:
        analyze_phase(step_mean_dot_flat, step_train_loss, "All steps")
    else:
        for start, end in phases:
            if start >= total_steps or end > total_steps or start >= end:
                print(f"Warning: invalid phase ({start}, {end}), skipping")
                continue
            phase_conflict = step_mean_dot_flat[start:end]
            phase_loss = step_train_loss[start:end]
            analyze_phase(phase_conflict, phase_loss, f"Steps {start}-{end-1}")
    
    print(f"{'='*60}")

def print_sample_conflict_loss_correlation(loss_npz_path, conflict_npz_path, delta_window=10, phases=None):
    loss_data = np.load(loss_npz_path)
    step_train_loss = loss_data["step_train_loss"]
    loss_data.close()
    
    conflict_data = np.load(conflict_npz_path, allow_pickle=True)
    step_sample_idx = conflict_data["step_sample_idx"]
    step_mean_dot_flat = conflict_data["step_mean_dot_flat"]
    conflict_data.close()
    
    total_steps = len(step_mean_dot_flat)
    
    def analyze_phase(step_sample_idx_phase, step_mean_dot_flat_phase, step_train_loss_phase, phase_label):
        loss_delta = np.zeros_like(step_train_loss_phase)
        for i in range(delta_window, len(step_train_loss_phase)):
            loss_delta[i] = step_train_loss_phase[i] - np.mean(step_train_loss_phase[i-delta_window:i])
        
        sample_conflict_count = defaultdict(int)
        sample_loss_delta_sum = defaultdict(float)
        sample_appear_count = defaultdict(int)
        
        for step_idx, (batch_indices, batch_dots) in enumerate(zip(step_sample_idx_phase, step_mean_dot_flat_phase)):
            if step_idx < delta_window:
                continue
            if batch_indices is None or len(batch_indices) == 0:
                continue
            
            is_conflict = []
            for d in batch_dots:
                if np.isnan(d):
                    is_conflict.append(False)
                else:
                    is_conflict.append(d < 0)
            
            for local_idx, sample_id in enumerate(batch_indices):
                sample_id = int(sample_id)
                sample_appear_count[sample_id] += 1
                if is_conflict[local_idx]:
                    sample_conflict_count[sample_id] += 1
                    sample_loss_delta_sum[sample_id] += loss_delta[step_idx]
        
        sample_ids = []
        conflict_ratios = []
        avg_loss_deltas = []
        
        for sample_id in sample_appear_count:
            appear = sample_appear_count[sample_id]
            conflict = sample_conflict_count[sample_id]
            if appear > 0:
                sample_ids.append(sample_id)
                conflict_ratios.append(conflict / appear)
                if conflict > 0:
                    avg_loss_deltas.append(sample_loss_delta_sum[sample_id] / conflict)
                else:
                    avg_loss_deltas.append(0.0)
        
        conflict_ratios = np.array(conflict_ratios)
        avg_loss_deltas = np.array(avg_loss_deltas)
        
        print(f"\n--- {phase_label} ---")
        if len(conflict_ratios) > 1:
            r_p, p_p = sp_stats.pearsonr(conflict_ratios, avg_loss_deltas)
            r_s, p_s = sp_stats.spearmanr(conflict_ratios, avg_loss_deltas)
            print(f"Samples analyzed: {len(conflict_ratios)}")
            print(f"Pearson correlation: r={r_p:.4f}, p={p_p:.4f} {'(significant)' if p_p < 0.05 else '(not significant)'}")
            print(f"Spearman correlation: r={r_s:.4f}, p={p_s:.4f} {'(significant)' if p_s < 0.05 else '(not significant)'}")
        else:
            print("Not enough samples for correlation analysis")
    
    print(f"\n{'='*60}")
    print(f"Loss file: {loss_npz_path}")
    print(f"Conflict file: {conflict_npz_path}")
    print(f"Delta window: {delta_window}")
    
    if phases is None:
        analyze_phase(step_sample_idx, step_mean_dot_flat, step_train_loss, "All steps")
    else:
        for start, end in phases:
            if start >= total_steps or end > total_steps or start >= end:
                print(f"Warning: invalid phase ({start}, {end}), skipping")
                continue
            phase_idx = step_sample_idx[start:end]
            phase_dot = step_mean_dot_flat[start:end]
            phase_loss = step_train_loss[start:end]
            analyze_phase(phase_idx, phase_dot, phase_loss, f"Steps {start}-{end-1}")
    
    print(f"{'='*60}")

def compute_conflict_loss_correlation_sliding(loss_npz_path, conflict_npz_path, delta_window=10, steps=200, visualize=False):
    from statsmodels.tsa.stattools import grangercausalitytests
    import matplotlib.pyplot as plt

    loss_data = np.load(loss_npz_path)
    step_train_loss = loss_data["step_train_loss"]
    loss_data.close()
    
    conflict_data = np.load(conflict_npz_path, allow_pickle=True)
    step_mean_dot_flat = conflict_data["step_mean_dot_flat"]
    conflict_data.close()
    
    total_steps = len(step_mean_dot_flat)
    
    conflict_count = []
    for batch_dots in step_mean_dot_flat:
        if batch_dots:
            clean = [d for d in batch_dots if not np.isnan(d)]
            conflict_count.append(sum(1 for d in clean if d < 0))
        else:
            conflict_count.append(0)
    conflict_count = np.array(conflict_count)

    loss_delta = np.zeros_like(step_train_loss)
    for i in range(delta_window, len(step_train_loss)):
        loss_delta[i] = step_train_loss[i] - np.mean(step_train_loss[i-delta_window:i])
    
    results = {
        "window_start": [],
        "pearson_r": [],
        "spearman_r": [],
        "pearson_p": [],
        "spearman_p": [],
        "pearson_sign": [],
        "spearman_sign": [],
        "granger_f": [],
        "granger_p": [],
        "granger_sign": []
    }
    
    for start in range(0, total_steps - steps + 1, steps // 2):
        end = start + steps
        if end > total_steps:
            break
        
        conflict_seg = conflict_count[start:end]
        loss_seg = loss_delta[start:end]
        
        if len(conflict_seg) < 2 or np.std(conflict_seg) == 0 or np.std(loss_seg) == 0:
            continue
        
        r_p, p_p = sp_stats.pearsonr(conflict_seg, loss_seg)
        r_s, p_s = sp_stats.spearmanr(conflict_seg, loss_seg)
        
        # Granger causality (lag=1): does conflict_seg Granger-cause loss_seg?
        try:
            data = np.column_stack([loss_seg, conflict_seg])
            gc_result = grangercausalitytests(data, maxlag=1, verbose=False)
            res = gc_result[1]
            f_val = res[0]['ssr_ftest'][0]
            p_val = res[0]['ssr_ftest'][1]
        except Exception:
            f_val = np.nan
            p_val = np.nan
        
        results["window_start"].append(start)
        results["pearson_r"].append(r_p)
        results["spearman_r"].append(r_s)
        results["pearson_p"].append(p_p)
        results["spearman_p"].append(p_s)
        results["granger_f"].append(f_val)
        results["granger_p"].append(p_val)
        
        if p_p < 0.05 and r_p > 0:
            results["pearson_sign"].append(1)
        elif p_p < 0.05 and r_p < 0:
            results["pearson_sign"].append(-1)
        else:
            results["pearson_sign"].append(0)
        
        if p_s < 0.05 and r_s > 0:
            results["spearman_sign"].append(1)
        elif p_s < 0.05 and r_s < 0:
            results["spearman_sign"].append(-1)
        else:
            results["spearman_sign"].append(0)
        
        if not np.isnan(p_val) and p_val < 0.05:
            results["granger_sign"].append(1)
        else:
            results["granger_sign"].append(0)

    # ---------- 寻找 first_target_window ----------
    results["first_target_window"] = None
    for i in range(len(results["window_start"])):
        p_val = results["granger_p"][i]
        f_val = results["granger_f"][i]
        granger_ok = (p_val is not None) and (not np.isnan(p_val)) and (p_val < 0.05) and (f_val > 0)
        corr_ok = (results["pearson_sign"][i] == 1) or (results["spearman_sign"][i] == 1)
        if granger_ok and corr_ok:
            start = results["window_start"][i]
            results["first_target_window"] = (int(start), int(start + steps - 1))
            print(f"first_target_window:{results["first_target_window"]}.")
            print(f"granger:{f_val}, pearson:{results["pearson_r"][i]}, spearman:{results["spearman_r"][i]}.")
            break
            
    if results["first_target_window"] == None:
        print("first_target_window doesn't exists")
    
    # ---------- 可视化 ----------
    if visualize:
        window_start = np.array(results["window_start"])
        pearson_r = np.array(results["pearson_r"])
        spearman_r = np.array(results["spearman_r"])
        pearson_p = np.array(results["pearson_p"])
        spearman_p = np.array(results["spearman_p"])
        granger_f = np.array(results["granger_f"])
        granger_p = np.array(results["granger_p"])
        
        pearson_r_sig = np.where(pearson_p < 0.05, pearson_r, 0)
        spearman_r_sig = np.where(spearman_p < 0.05, spearman_r, 0)
        granger_f_sig = np.where((~np.isnan(granger_p)) & (granger_p < 0.05), granger_f, 0)
        
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(window_start, pearson_r_sig, marker='o', label='Pearson r (sig.)')
        ax1.plot(window_start, spearman_r_sig, marker='s', label='Spearman r (sig.)')
        ax1.axhline(0, color='gray', linewidth=0.8)
        ax1.set_xlabel('window_start')
        ax1.set_ylabel('correlation (0 = not significant)')
        ax1.set_title('Significant Pearson/Spearman correlation over sliding windows')
        ax1.legend()
        fig1.tight_layout()
        
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(window_start, granger_f_sig, marker='^', color='tab:red', label='Granger F (sig.)')
        ax2.axhline(0, color='gray', linewidth=0.8)
        ax2.set_xlabel('window_start')
        ax2.set_ylabel('F statistic (0 = not significant)')
        ax2.set_title('Significant Granger causality (lag=1) over sliding windows')
        ax2.legend()
        fig2.tight_layout()
        
        plt.show()
    
    return results

def compute_sample_conflict_loss_correlation_sliding(loss_npz_path, conflict_npz_path, delta_window=10, steps=100):
    loss_data = np.load(loss_npz_path)
    step_train_loss = loss_data["step_train_loss"]
    loss_data.close()
    
    conflict_data = np.load(conflict_npz_path, allow_pickle=True)
    step_sample_idx = conflict_data["step_sample_idx"]
    step_mean_dot_flat = conflict_data["step_mean_dot_flat"]
    conflict_data.close()
    
    total_steps = len(step_mean_dot_flat)
    
    def analyze_window(start, end):
        window_idx = step_sample_idx[start:end]
        window_dot = step_mean_dot_flat[start:end]
        window_loss = step_train_loss[start:end]
        
        loss_delta = np.zeros_like(window_loss)
        for i in range(delta_window, len(window_loss)):
            loss_delta[i] = window_loss[i] - np.mean(window_loss[i-delta_window:i])
        
        sample_conflict_count = defaultdict(int)
        sample_loss_delta_sum = defaultdict(float)
        sample_appear_count = defaultdict(int)
        
        for step_idx, (batch_indices, batch_dots) in enumerate(zip(window_idx, window_dot)):
            if step_idx < delta_window:
                continue
            if batch_indices is None or len(batch_indices) == 0:
                continue
            
            is_conflict = []
            for d in batch_dots:
                if np.isnan(d):
                    is_conflict.append(False)
                else:
                    is_conflict.append(d < 0)
            
            for local_idx, sample_id in enumerate(batch_indices):
                sample_id = int(sample_id)
                sample_appear_count[sample_id] += 1
                if is_conflict[local_idx]:
                    sample_conflict_count[sample_id] += 1
                    sample_loss_delta_sum[sample_id] += loss_delta[step_idx]
        
        conflict_ratios = []
        avg_loss_deltas = []
        for sample_id in sample_appear_count:
            appear = sample_appear_count[sample_id]
            conflict = sample_conflict_count[sample_id]
            if appear > 0:
                conflict_ratios.append(conflict / appear)
                if conflict > 0:
                    avg_loss_deltas.append(sample_loss_delta_sum[sample_id] / conflict)
                else:
                    avg_loss_deltas.append(0.0)
        
        if len(conflict_ratios) > 1:
            r_p, p_p = sp_stats.pearsonr(conflict_ratios, avg_loss_deltas)
            r_s, p_s = sp_stats.spearmanr(conflict_ratios, avg_loss_deltas)
            return r_p, p_p, r_s, p_s
        else:
            return None, None, None, None
    
    results = {
        "window_centers": [],
        "pearson_r": [],
        "spearman_r": [],
        "pearson_p": [],
        "spearman_p": [],
        "pearson_sign": [],
        "spearman_sign": []
    }
    
    for start in range(0, total_steps - steps + 1, steps // 2):
        end = start + steps
        if end > total_steps:
            break
        
        r_p, p_p, r_s, p_s = analyze_window(start, end)
        if r_p is None:
            continue
        
        results["window_centers"].append((start + end) // 2)
        results["pearson_r"].append(r_p)
        results["spearman_r"].append(r_s)
        results["pearson_p"].append(p_p)
        results["spearman_p"].append(p_s)
        
        if p_p < 0.05 and r_p > 0:
            results["pearson_sign"].append(1)
        elif p_p < 0.05 and r_p < 0:
            results["pearson_sign"].append(-1)
        else:
            results["pearson_sign"].append(0)
        
        if p_s < 0.05 and r_s > 0:
            results["spearman_sign"].append(1)
        elif p_s < 0.05 and r_s < 0:
            results["spearman_sign"].append(-1)
        else:
            results["spearman_sign"].append(0)
    
    return results

def aggregate_and_plot_sliding_correlations(loss_files, conflict_files, steps=100, method="step", align="start"):
    all_centers = []
    all_pearson_signs = []
    all_spearman_signs = []
    
    for loss_path, conflict_path in zip(loss_files, conflict_files):
        if method == "step":
            result = compute_conflict_loss_correlation_sliding(loss_path, conflict_path, steps=steps)
        else:
            result = compute_sample_conflict_loss_correlation_sliding(loss_path, conflict_path, steps=steps)
        
        if not result["window_centers"]:
            continue
        
        all_centers.append(result["window_centers"])
        all_pearson_signs.append(result["pearson_sign"])
        all_spearman_signs.append(result["spearman_sign"])
    
    if not all_centers:
        print("No valid results")
        return
    
    min_len = min(len(c) for c in all_centers)
    
    if align == "end":
        all_centers = [c[-min_len:] for c in all_centers]
        all_pearson_signs = [s[-min_len:] for s in all_pearson_signs]
        all_spearman_signs = [s[-min_len:] for s in all_spearman_signs]
    
    centers = [np.mean([c[i] for c in all_centers]) for i in range(min_len)]
    
    pearson_pos_pct = []
    pearson_neg_pct = []
    spearman_pos_pct = []
    spearman_neg_pct = []
    
    for i in range(min_len):
        pearson_vals = [signs[i] for signs in all_pearson_signs]
        spearman_vals = [signs[i] for signs in all_spearman_signs]
        
        pearson_pos_pct.append(sum(1 for v in pearson_vals if v == 1) / len(pearson_vals) * 100)
        pearson_neg_pct.append(sum(1 for v in pearson_vals if v == -1) / len(pearson_vals) * 100)
        spearman_pos_pct.append(sum(1 for v in spearman_vals if v == 1) / len(spearman_vals) * 100)
        spearman_neg_pct.append(sum(1 for v in spearman_vals if v == -1) / len(spearman_vals) * 100)
    
    title_suffix = f"first {min_len} windows" if align == "start" else f"last {min_len} windows"
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(centers, pearson_pos_pct, 'g-o', label='Significant Positive')
    axes[0].plot(centers, pearson_neg_pct, 'r-o', label='Significant Negative')
    axes[0].fill_between(centers, 0, pearson_pos_pct, color='green', alpha=0.2)
    axes[0].fill_between(centers, 0, pearson_neg_pct, color='red', alpha=0.2)
    axes[0].set_xlabel('Step (window center)')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title(f'Pearson: {title_suffix}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(centers, spearman_pos_pct, 'g-o', label='Significant Positive')
    axes[1].plot(centers, spearman_neg_pct, 'r-o', label='Significant Negative')
    axes[1].fill_between(centers, 0, spearman_pos_pct, color='green', alpha=0.2)
    axes[1].fill_between(centers, 0, spearman_neg_pct, color='red', alpha=0.2)
    axes[1].set_xlabel('Step (window center)')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title(f'Spearman: {title_suffix}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'{method.capitalize()}-wise Analysis: {len(loss_files)} experiments')
    plt.tight_layout()
    plt.show()

def aggregate_and_plot_sliding_correlations_by_phase(loss_files, conflict_files, num_phases=10, method="step"):
    all_phase_results = []
    
    for loss_path, conflict_path in zip(loss_files, conflict_files):
        loss_data = np.load(loss_path)
        step_train_loss = loss_data["step_train_loss"]
        loss_data.close()
        
        conflict_data = np.load(conflict_path, allow_pickle=True)
        step_sample_idx = conflict_data["step_sample_idx"]
        step_mean_dot_flat = conflict_data["step_mean_dot_flat"]
        conflict_data.close()
        
        total_steps = len(step_mean_dot_flat)
        phase_size = total_steps // num_phases
        
        if phase_size < 2:
            continue
        
        phase_results = []
        
        for phase_idx in range(num_phases):
            start = phase_idx * phase_size
            end = (phase_idx + 1) * phase_size if phase_idx < num_phases - 1 else total_steps
            
            if method == "step":
                phase_dot = step_mean_dot_flat[start:end]
                phase_loss = step_train_loss[start:end]
                
                conflict_count = []
                for batch_dots in phase_dot:
                    if batch_dots:
                        clean = [d for d in batch_dots if not np.isnan(d)]
                        conflict_count.append(sum(1 for d in clean if d < 0))
                    else:
                        conflict_count.append(0)
                
                loss_delta = np.zeros_like(phase_loss)
                delta_window = 10
                for i in range(delta_window, len(phase_loss)):
                    loss_delta[i] = phase_loss[i] - np.mean(phase_loss[i-delta_window:i])
                
                conflict_trim = conflict_count[delta_window:]
                delta_trim = loss_delta[delta_window:]
                
                if len(delta_trim) > 1 and np.std(conflict_trim) > 0 and np.std(delta_trim) > 0:
                    r_p, p_p = sp_stats.pearsonr(conflict_trim, delta_trim)
                    r_s, p_s = sp_stats.spearmanr(conflict_trim, delta_trim)
                    
                    if p_p < 0.05 and r_p > 0:
                        pearson_sign = 1
                    elif p_p < 0.05 and r_p < 0:
                        pearson_sign = -1
                    else:
                        pearson_sign = 0
                    
                    if p_s < 0.05 and r_s > 0:
                        spearman_sign = 1
                    elif p_s < 0.05 and r_s < 0:
                        spearman_sign = -1
                    else:
                        spearman_sign = 0
                    
                    phase_results.append((pearson_sign, spearman_sign))
                else:
                    phase_results.append((0, 0))
            else:
                phase_idx_data = step_sample_idx[start:end]
                phase_dot = step_mean_dot_flat[start:end]
                phase_loss = step_train_loss[start:end]

                loss_delta = np.zeros_like(phase_loss)
                delta_window = 10
                for i in range(delta_window, len(phase_loss)):
                    loss_delta[i] = phase_loss[i] - np.mean(phase_loss[i-delta_window:i])

                sample_conflict_count = defaultdict(int)
                sample_loss_delta_sum = defaultdict(float)
                sample_appear_count = defaultdict(int)
                
                for step_idx, (batch_indices, batch_dots) in enumerate(zip(phase_idx_data, phase_dot)):
                    if step_idx < delta_window:
                        continue
                    if batch_indices is None or len(batch_indices) == 0:
                        continue
                    
                    is_conflict = []
                    for d in batch_dots:
                        if np.isnan(d):
                            is_conflict.append(False)
                        else:
                            is_conflict.append(d < 0)
                    
                    for local_idx, sample_id in enumerate(batch_indices):
                        sample_id = int(sample_id)
                        sample_appear_count[sample_id] += 1
                        if is_conflict[local_idx]:
                            sample_conflict_count[sample_id] += 1
                            sample_loss_delta_sum[sample_id] += loss_delta[step_idx]
                
                conflict_ratios = []
                avg_loss_deltas = []
                for sample_id in sample_appear_count:
                    appear = sample_appear_count[sample_id]
                    conflict = sample_conflict_count[sample_id]
                    if appear > 0:
                        conflict_ratios.append(conflict / appear)
                        if conflict > 0:
                            avg_loss_deltas.append(sample_loss_delta_sum[sample_id] / conflict)
                        else:
                            avg_loss_deltas.append(0.0)
                
                if len(conflict_ratios) > 1 and np.std(conflict_ratios) > 0 and np.std(avg_loss_deltas) > 0:
                    r_p, p_p = sp_stats.pearsonr(conflict_ratios, avg_loss_deltas)
                    r_s, p_s = sp_stats.spearmanr(conflict_ratios, avg_loss_deltas)
                    
                    if p_p < 0.05 and r_p > 0:
                        pearson_sign = 1
                    elif p_p < 0.05 and r_p < 0:
                        pearson_sign = -1
                    else:
                        pearson_sign = 0
                    
                    if p_s < 0.05 and r_s > 0:
                        spearman_sign = 1
                    elif p_s < 0.05 and r_s < 0:
                        spearman_sign = -1
                    else:
                        spearman_sign = 0
                    
                    phase_results.append((pearson_sign, spearman_sign))
                else:
                    phase_results.append((0, 0))
        
        if len(phase_results) == num_phases:
            all_phase_results.append(phase_results)
    
    if not all_phase_results:
        print("No valid results")
        return

    pearson_pos_pct = []
    pearson_neg_pct = []
    spearman_pos_pct = []
    spearman_neg_pct = []
    
    for phase_idx in range(num_phases):
        pearson_vals = [r[phase_idx][0] for r in all_phase_results]
        spearman_vals = [r[phase_idx][1] for r in all_phase_results]
        
        pearson_pos_pct.append(sum(1 for v in pearson_vals if v == 1) / len(pearson_vals) * 100)
        pearson_neg_pct.append(sum(1 for v in pearson_vals if v == -1) / len(pearson_vals) * 100)
        spearman_pos_pct.append(sum(1 for v in spearman_vals if v == 1) / len(spearman_vals) * 100)
        spearman_neg_pct.append(sum(1 for v in spearman_vals if v == -1) / len(spearman_vals) * 100)
    
    x_pos = range(num_phases)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(x_pos, pearson_pos_pct, 'g-o', label='Significant Positive', linewidth=2)
    axes[0].plot(x_pos, pearson_neg_pct, 'r-o', label='Significant Negative', linewidth=2)
    axes[0].fill_between(x_pos, 0, pearson_pos_pct, color='green', alpha=0.2)
    axes[0].fill_between(x_pos, 0, pearson_neg_pct, color='red', alpha=0.2)
    axes[0].set_xlabel('Phase')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title(f'Pearson: Significant Correlation by Phase (num_phases={num_phases})')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"{i+1}" for i in range(num_phases)])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(x_pos, spearman_pos_pct, 'g-o', label='Significant Positive', linewidth=2)
    axes[1].plot(x_pos, spearman_neg_pct, 'r-o', label='Significant Negative', linewidth=2)
    axes[1].fill_between(x_pos, 0, spearman_pos_pct, color='green', alpha=0.2)
    axes[1].fill_between(x_pos, 0, spearman_neg_pct, color='red', alpha=0.2)
    axes[1].set_xlabel('Phase')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title(f'Spearman: Significant Correlation by Phase (num_phases={num_phases})')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"{i+1}" for i in range(num_phases)])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'{method.capitalize()}-wise Analysis: {len(loss_files)} experiments, {num_phases} phases')
    plt.tight_layout()
    plt.show()

def compare_npz(file1, file2):
    data1 = np.load(file1, allow_pickle=True)
    data2 = np.load(file2, allow_pickle=True)

    keys1, keys2 = set(data1.files), set(data2.files)

    if keys1 != keys2:
        only_in_1 = keys1 - keys2
        only_in_2 = keys2 - keys1
        if only_in_1:
            print(f"仅在 {file1} 中存在的键: {only_in_1}")
        if only_in_2:
            print(f"仅在 {file2} 中存在的键: {only_in_2}")
        print("两个文件存在差异")
        return

    all_equal = True
    for key in sorted(keys1):
        arr1, arr2 = data1[key], data2[key]

        if arr1.shape != arr2.shape:
            all_equal = False
            print(f"键 '{key}' 形状不同: {arr1.shape} vs {arr2.shape}")
            continue

        if arr1.dtype != arr2.dtype:
            all_equal = False
            print(f"键 '{key}' 数据类型不同: {arr1.dtype} vs {arr2.dtype}")
            continue

        try:
            equal = np.array_equal(arr1, arr2, equal_nan=True)
        except TypeError:
            equal = np.array_equal(arr1, arr2)

        if not equal:
            all_equal = False
            print(f"键 '{key}' 数值不同")

    if all_equal:
        print("两个文件完全一致")
    else:
        print("两个文件存在差异")

def plot_val_loss_compare(normal_loss_npz_path, method_loss_npz_path2):
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_loss_npz_path, method_loss_npz_path2], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            losses = np.asarray(data["epoch_val_loss"]).squeeze()
        plt.plot(np.arange(1, len(losses) + 1), losses, label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_train_loss_compare(normal_loss_npz_path1, method_loss_npz_path2):
    """
    打印epoch个，每个是一个epoch所有steps的平均train loss
    """
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_loss_npz_path1, method_loss_npz_path2], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            step_losses = np.asarray(data["step_train_loss"]).squeeze()
            boundaries = np.asarray(data["epoch_boundaries"]).astype(int).squeeze()
        starts = np.concatenate([[0], boundaries[:-1]])
        losses = np.array([step_losses[s:e].mean() for s, e in zip(starts, boundaries)])
        plt.plot(np.arange(1, len(losses) + 1), losses, label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Train Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_conflict_compare(normal_loss_npz_path, method_loss_npz_path, normal_conflict_npz_path, method_conflict_npz_path):
    """
    打印epoch个，每个是一个epoch的所有steps的平均情况（以及对应的标准差）
    """
    names = ["normal", "pcgrad"]
    results = []
    for loss_path, conflict_path in zip([normal_loss_npz_path, method_loss_npz_path], [normal_conflict_npz_path, method_conflict_npz_path]):
        with np.load(loss_path, allow_pickle=True) as data:
            boundaries = np.asarray(data["epoch_boundaries"]).astype(int).squeeze()
        with np.load(conflict_path, allow_pickle=True) as data:
            step_dots = data["step_pairwise_dot_flat"]
        starts = np.concatenate([[0], boundaries[:-1]])
        res = {k: [] for k in ["all", "pos", "neg", "all_std", "pos_std", "neg_std", "ratio"]}
        for s, e in zip(starts, boundaries):
            parts = [np.asarray(step_dots[i], dtype=float).ravel() for i in range(s, e)]
            x = np.concatenate(parts) if parts else np.array([])
            pos, neg = x[x > 0], x[x < 0]
            res["all"].append(x.mean() if len(x) else np.nan)
            res["pos"].append(pos.mean() if len(pos) else np.nan)
            res["neg"].append(neg.mean() if len(neg) else np.nan)
            res["all_std"].append(x.std() if len(x) else np.nan)
            res["pos_std"].append(pos.std() if len(pos) else np.nan)
            res["neg_std"].append(neg.std() if len(neg) else np.nan)
            res["ratio"].append((x < 0).mean() if len(x) else np.nan)
        results.append({k: np.array(v) for k, v in res.items()})

    def label_end(ax, y, text, color):
        valid = np.where(~np.isnan(y))[0]
        if len(valid) == 0:
            return
        k = valid[-1]
        ax.annotate(text, (k + 1, y[k]), xytext=(4, 0), textcoords="offset points",
                    color=color, fontsize=9, va="center", annotation_clip=False)

    base_colors = {"normal": {"all": "#1f77b4", "pos": "#6baed6", "neg": "#08306b"},
                   "pcgrad": {"all": "#d62728", "pos": "#fc9272", "neg": "#7f0000"}}

    for suffix, ylabel in [("", "Pairwise Gradient Dot Product"),
                           ("_std", "Std of Pairwise Gradient Dot Product")]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, res in zip(names, results):
            for kind in ["all", "pos", "neg"]:
                y = res[kind + suffix]
                c = base_colors[name][kind]
                ax.plot(np.arange(1, len(y) + 1), y, color=c)
                label_end(ax, y, f"{name}-{kind}", c)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.subplots_adjust(right=0.88)

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, res in zip(names, results):
        y = res["ratio"]
        c = base_colors[name]["all"]
        ax.plot(np.arange(1, len(y) + 1), y, color=c)
        label_end(ax, y, name, c)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative Pair Ratio")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.subplots_adjust(right=0.88)

    plt.show()

def plot_norm_compare(normal_loss_npz_path, method_loss_npz_path, normal_conflict_npz_path, method_conflict_npz_path):
    names = ["normal", "pcgrad"]
    colors = ["#1f77b4", "#d62728"]
    means_all, stds_all = [], []
    for loss_path, conflict_path in zip([normal_loss_npz_path, method_loss_npz_path], [normal_conflict_npz_path, method_conflict_npz_path]):
        with np.load(loss_path, allow_pickle=True) as data:
            boundaries = np.asarray(data["epoch_boundaries"]).astype(int).squeeze()
        with np.load(conflict_path, allow_pickle=True) as data:
            step_norms = data["step_sample_norm_flat"]
        starts = np.concatenate([[0], boundaries[:-1]])
        means, stds = [], []
        for s, e in zip(starts, boundaries):
            parts = [np.asarray(step_norms[i], dtype=float).ravel() for i in range(s, e)]
            x = np.concatenate(parts) if parts else np.array([])
            means.append(x.mean() if len(x) else np.nan)
            stds.append(x.std() if len(x) else np.nan)
        means_all.append(np.array(means))
        stds_all.append(np.array(stds))

    for results, ylabel in [(means_all, "Mean Sample Gradient Norm"),
                            (stds_all, "Std of Sample Gradient Norm")]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, y, c in zip(names, results, colors):
            ax.plot(np.arange(1, len(y) + 1), y, color=c)
            valid = np.where(~np.isnan(y))[0]
            if len(valid):
                k = valid[-1]
                ax.annotate(name, (k + 1, y[k]), xytext=(4, 0), textcoords="offset points",
                            color=c, fontsize=9, va="center", annotation_clip=False)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.subplots_adjust(right=0.88)
    plt.show()

def print_detailed_test_metrics(normal_test_npz_path, method_test_npz_path, n_groups=4, plot_vars=None):
    df_test = pd.read_csv(cfg.TEST_PATH, parse_dates=[cfg.TIMESTAMP_COL])
    starts = np.arange(0, len(df_test) - cfg.INPUT_LEN - cfg.PRED_LEN + 1, cfg.STRIDE)

    feat_cols = [c for c in df_test.select_dtypes(include=[np.number]).columns if c != cfg.TARGET_COL]
    vals = df_test[feat_cols].values
    feats = np.array([vals[s:s + cfg.INPUT_LEN].mean(0) for s in starts])

    group_ids, group_bins = {}, {}
    for j, col in enumerate(feat_cols):
        g, bins = pd.qcut(feats[:, j], n_groups, labels=False, retbins=True, duplicates="drop")
        group_ids[col], group_bins[col] = g, bins

    names = ["normal", "pcgrad"]
    all_results = []
    for npz_path in [normal_test_npz_path, method_test_npz_path]:
        with np.load(npz_path) as data:
            pred, true = data["pred"], data["true"]
            pred_inv, true_inv = data["pred_inv"], data["true_inv"]
        N = len(pred)
        assert len(starts) == N, f"sample count mismatch: dataset={len(starts)}, npz={N}"

        err = (pred - true).reshape(N, -1)
        err_inv = (pred_inv - true_inv).reshape(N, -1)
        s_mae, s_mse = np.abs(err).mean(1), (err ** 2).mean(1)
        s_mae_inv, s_mse_inv = np.abs(err_inv).mean(1), (err_inv ** 2).mean(1)

        results = {}
        for col in feat_cols:
            g, bins = group_ids[col], group_bins[col]
            groups = []
            for k in range(len(bins) - 1):
                m = g == k
                groups.append({
                    "range": (bins[k], bins[k + 1]),
                    "n": int(m.sum()),
                    "mae": s_mae[m].mean(),
                    "mse": s_mse[m].mean(),
                    "mae_inv": s_mae_inv[m].mean(),
                    "mse_inv": s_mse_inv[m].mean(),
                })
            results[col] = groups
        all_results.append(results)

    if plot_vars is None:
        plot_vars = feat_cols
    missing = [v for v in plot_vars if v not in feat_cols]
    if missing:
        raise KeyError(f"variables not found: {missing}, available: {feat_cols}")

    cmap = plt.get_cmap("tab10")
    var_colors = {col: cmap(i % 10) for i, col in enumerate(feat_cols)}

    def darken(color, factor=0.6):
        r, g, b = mcolors.to_rgb(color)
        return (r * factor, g * factor, b * factor)

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, results in zip(names, all_results):
        for col in plot_vars:
            y = np.array([d["mae"] for d in results[col]])
            x = np.arange(1, len(y) + 1)
            c = var_colors[col] if name == "normal" else darken(var_colors[col])
            ax.plot(x, y, color=c, linestyle="-", marker="o", markersize=4)
            ax.annotate(f"{col}-{name}", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                        color=c, fontsize=9, va="center", annotation_clip=False)
    ax.set_xticks(np.arange(1, n_groups + 1))
    ax.set_xticklabels([f"G{k}" for k in range(1, n_groups + 1)])
    ax.set_xlabel("Group")
    ax.set_ylabel("Normalized MAE")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.subplots_adjust(right=0.85)
    plt.show()

    return {"normal": all_results[0], "pcgrad": all_results[1]}

def plot_sample_conflict(normal_loss_npz_path, method_loss_npz_path, normal_conflict_npz_path, method_conflict_npz_path, anchors, n_groups=10, epoch_range=(1, 2)):
    a, b = epoch_range
    if a < 1:
        raise ValueError(f"epoch_range={list(epoch_range)}: epochs start from 1")
    if b <= a:
        raise ValueError(f"epoch_range={list(epoch_range)}: end must be greater than start, [1,2] means epoch 1 only")
    range_text = f"Epoch {a}" if b - a == 1 else f"Epochs {a}-{b - 1}"

    df_train = pd.read_csv(cfg.TRAIN_PATH, parse_dates=[cfg.TIMESTAMP_COL])
    starts = np.arange(0, len(df_train) - cfg.INPUT_LEN - cfg.PRED_LEN + 1, cfg.STRIDE)

    feat_cols = [c for c in df_train.select_dtypes(include=[np.number]).columns if c != cfg.TARGET_COL]
    vals = df_train[feat_cols].values
    feats = np.array([vals[s:s + cfg.INPUT_LEN].mean(0) for s in starts])
    group_ids = {col: np.asarray(pd.qcut(feats[:, j], n_groups, labels=False, duplicates="drop"), dtype=int)
                 for j, col in enumerate(feat_cols)}

    parsed = []
    for s in anchors:
        var, q = s.rsplit("_q", 1)
        k = int(q) - 1
        if var not in group_ids:
            raise KeyError(f"{s}: variable '{var}' not found, available: {feat_cols}")
        G = group_ids[var].max() + 1
        if not 0 <= k < G:
            raise KeyError(f"{s}: '{var}' only has {G} groups after qcut")
        parsed.append((s, var, k, G))

    names = ["normal", "pcgrad"]
    all_results = []
    for loss_path, conflict_path, name in zip([normal_loss_npz_path, method_loss_npz_path], [normal_conflict_npz_path, method_conflict_npz_path], names):
        with np.load(loss_path, allow_pickle=True) as data:
            boundaries = np.asarray(data["epoch_boundaries"]).astype(int).squeeze()
        if b - 1 > len(boundaries):
            raise ValueError(f"{name}: epoch_range={list(epoch_range)} exceeds the {len(boundaries)} epochs available")
        step_start = 0 if a == 1 else int(boundaries[a - 2])
        step_end = int(boundaries[b - 2])

        with np.load(conflict_path, allow_pickle=True) as data:
            step_idx = data["step_sample_idx"][step_start:step_end]
            step_dots = data["step_pairwise_dot_flat"][step_start:step_end]

        ids_i, ids_j, dots = [], [], []
        cache = {}
        for idx, d in zip(step_idx, step_dots):
            idx = np.asarray(idx).ravel().astype(int)
            d = np.asarray(d, dtype=float).ravel()
            B = len(idx)
            if len(d) != B * (B - 1) // 2:
                continue
            if B not in cache:
                cache[B] = np.triu_indices(B, 1)
            p, q = cache[B]
            ids_i.append(idx[p])
            ids_j.append(idx[q])
            dots.append(d)
        ids_i, ids_j, dots = np.concatenate(ids_i), np.concatenate(ids_j), np.concatenate(dots)

        res = {}
        for s, var, k, G in parsed:
            gi, gj = group_ids[var][ids_i], group_ids[var][ids_j]
            one_end = (gi == k) ^ (gj == k)
            other = np.where(gi == k, gj, gi)
            xs, ratios, means, ns = [], [], [], []
            for g in range(G):
                if g == k:
                    continue
                m = one_end & (other == g)
                d = dots[m]
                xs.append(g + 1)
                ns.append(int(m.sum()))
                ratios.append((d < 0).mean() if len(d) else np.nan)
                means.append(d.mean() if len(d) else np.nan)
            res[s] = {"x": np.array(xs), "ratio": np.array(ratios), "mean": np.array(means), "n": np.array(ns)}
        all_results.append(res)

    cmap = plt.get_cmap("tab10")
    var_colors = {col: cmap(i % 10) for i, col in enumerate(feat_cols)}

    def darken(color, factor=0.6):
        r, g, b_ = mcolors.to_rgb(color)
        return (r * factor, g * factor, b_ * factor)

    for key, ylabel in [("ratio", "Negative Pair Ratio"), ("mean", "Mean Pairwise Gradient Dot Product")]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, res in zip(names, all_results):
            for s, var, k, G in parsed:
                x, y = res[s]["x"], res[s][key]
                c = var_colors[var] if name == "normal" else darken(var_colors[var])
                ax.plot(x, y, color=c, linestyle="-", marker="o", markersize=4)
                valid = np.where(~np.isnan(y))[0]
                if len(valid):
                    j = valid[-1]
                    ax.annotate(f"{s}-{name}", (x[j], y[j]), xytext=(5, 0), textcoords="offset points",
                                color=c, fontsize=9, va="center", annotation_clip=False)
        max_g = max(G for _, _, _, G in parsed)
        ax.set_xticks(np.arange(1, max_g + 1))
        ax.set_xticklabels([f"q{g}" for g in range(1, max_g + 1)])
        ax.set_xlabel("Group paired with the anchor")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} ({range_text})")
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.subplots_adjust(right=0.82)
    plt.show()

    return {"normal": all_results[0], "pcgrad": all_results[1]}

def get_val_loss_len(loss_npz_path):
    data = np.load(loss_npz_path)
    epoch_val_loss = data["epoch_val_loss"]
    data.close()
    return len(epoch_val_loss)

def plot_old_new_sim_compare(normal_conflict_npz_path, method_conflict_npz_path):
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_conflict_npz_path, method_conflict_npz_path], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            sim = np.asarray(data["old_new_sim"]).squeeze()
        plt.plot(np.arange(1, len(sim) + 1), sim, label=label)
    plt.xlabel("Step")
    plt.ylabel("Cosine Similarity (aligned vs original mean grad)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_old_new_norm_ratio_compare(normal_conflict_npz_path, method_conflict_npz_path):
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_conflict_npz_path, method_conflict_npz_path], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            sim = np.asarray(data["old_new_ratio"]).squeeze()
        plt.plot(np.arange(1, len(sim) + 1), sim, label=label)
    plt.xlabel("Step")
    plt.ylabel("Norm Ratio (aligned / original mean grad)")
    plt.ylim(0.0, 2.5)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_step_align_count_compare(normal_conflict_npz_path, method_conflict_npz_path,
                                  step_range=None):
    """
    step_range: (start, end) 元组，按 1-based 的 step 编号，闭区间。
                例如 (100, 500) 表示画第 100 到第 500 步。
                None 表示画全部 steps。
    """
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_conflict_npz_path, method_conflict_npz_path], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            n_pairs = np.asarray(data["step_n_pairs"]).squeeze()

        steps = np.arange(1, len(n_pairs) + 1)

        if step_range is not None:
            start, end = step_range
            mask = (steps >= start) & (steps <= end)
            steps, n_pairs = steps[mask], n_pairs[mask]

        plt.plot(steps, n_pairs, label=label)

    plt.xlabel("Step")
    plt.ylabel("Number of aligned pairs")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def t_test(normal_path, method_path, alpha=0.05, conflict_phases=None):
    """
    对 normal_path 与 method_path 下同 (bs, pl) 的实验分组做配对 t 检验。
    组内以相同 sd（文件夹名完全一致）配对，差值 = method - normal。
    检验指标：MAE、MSE（来自 test.npz）、conflict ratio（来自 conflict.npz），
    以及条件 MAE：仅保留 method 的 conflict ratio 低于 normal 的 seed 后的 MAE。

    conflict_phases: None 表示使用所有 step；或 [(start, end), ...]
    """
    conflict_name = "conflict.npz"

    # ---------- 辅助函数 ----------
    def load_pred_metrics(npz_path):
        data = np.load(npz_path)
        pred, true = data["pred"], data["true"]
        data.close()
        err = pred - true
        return float(np.mean(np.abs(err))), float(np.mean(err ** 2))

    def load_conflict_ratio(npz_path):
        # conflict ratio = 负 dot 数量 / 有效 dot 总数；文件缺失或无有效值返回 nan
        if not os.path.isfile(npz_path):
            return np.nan
        data = np.load(npz_path, allow_pickle=True)
        step_dots = data["step_pairwise_dot_flat"]
        data.close()

        if conflict_phases is None:
            selected = step_dots
        else:
            total = len(step_dots)
            selected = []
            for start, end in conflict_phases:
                if start >= total or end > total or start >= end:
                    continue
                selected.extend(step_dots[start:end])

        all_dots = []
        for batch_dots in selected:
            if batch_dots is not None and len(batch_dots) > 0:
                all_dots.extend(d for d in batch_dots if not np.isnan(d))
        if len(all_dots) == 0:
            return np.nan
        return float(np.mean(np.asarray(all_dots) < 0))

    def paired_test_and_print(label, seeds, vals_n, vals_m):
        """
        seeds: 与 vals_n / vals_m 一一对应的 seed 列表。
        先过滤 nan，再打印实际参与该 t-test 的 seed，最后输出统计结果。
        """
        seeds = np.asarray(seeds)
        vals_n, vals_m = np.asarray(vals_n, float), np.asarray(vals_m, float)
        valid = ~(np.isnan(vals_n) | np.isnan(vals_m))
        seeds, vals_n, vals_m = seeds[valid], vals_n[valid], vals_m[valid]
        n = len(vals_n)

        print(f"  --- {label} ---")
        print(f"    涉及 seed 数 = {n}, seeds = {seeds.tolist()}")
        if n < 2:
            print(f"    有效样本数={n} < 2，无法进行 t-test")
            return False

        diff = vals_m - vals_n
        mean_d = diff.mean()
        std_d = diff.std(ddof=1)
        t_stat, p_val = sp_stats.ttest_rel(vals_m, vals_n)

        if np.isnan(p_val):
            conclusion = "差值全部相同(方差为0)，无法判断"
        elif p_val < alpha:
            conclusion = (f"显著更低 (method < normal, p<{alpha})" if mean_d < 0
                          else f"显著更高 (method > normal, p<{alpha})")
        else:
            conclusion = f"无显著差异 (p>={alpha})"

        print(f"    Normal mean = {vals_n.mean():.4f}, Method mean = {vals_m.mean():.4f}")
        print(f"    Diff (method - normal): mean = {mean_d:.4f}, std = {std_d:.4f}")
        print(f"    t = {t_stat:.4f}, p-value = {p_val:.4f}, df = {n - 1}")
        print(f"    结论: {conclusion}")
        return True

    # ---------- 目录扫描 ----------
    pattern = re.compile(r"^sd(\d+)bs(\d+)pl(\d+)$")

    all_normal = sorted(os.listdir(normal_path))
    all_method = sorted(os.listdir(method_path))

    normal_dirs = {d for d in all_normal
                   if os.path.isfile(os.path.join(normal_path, d, "test.npz"))}
    method_dirs = {d for d in all_method
                   if os.path.isfile(os.path.join(method_path, d, "test.npz"))}
    common = sorted(normal_dirs & method_dirs)

    print(f"\n{'#'*60}")
    print("[检查] 目录扫描结果")
    print(f"  normal_path: {normal_path}")
    print(f"    条目数={len(all_normal)}, 含 test.npz 的文件夹数={len(normal_dirs)}")
    print(f"  method_path: {method_path}")
    print(f"    条目数={len(all_method)}, 含 test.npz 的文件夹数={len(method_dirs)}")
    print(f"  两边共有(文件夹名相同且都有 test.npz): {len(common)}")
    only_n = sorted(normal_dirs - method_dirs)
    only_m = sorted(method_dirs - normal_dirs)
    if only_n:
        print(f"  [警告] 仅 normal 有(未参与配对): {only_n}")
    if only_m:
        print(f"  [警告] 仅 method 有(未参与配对): {only_m}")

    groups = defaultdict(list)
    skipped = []
    for name in common:
        m = pattern.match(name)
        if m is None:
            skipped.append(name)
            continue
        sd, bs, pl = int(m.group(1)), int(m.group(2)), int(m.group(3))
        groups[(bs, pl)].append((sd, name))

    if skipped:
        print(f"  [警告] 文件夹名不符合 sd*bs*pl* 格式，已跳过: {skipped}")

    print(f"\n[检查] 共检测到 {len(groups)} 个不同的 (bs, pl) 组合，即 {len(groups)} 组 t-test")
    print(f"{'#'*60}")

    # ---------- 逐组 t-test ----------
    n_valid = 0
    for idx, ((bs, pl), items) in enumerate(sorted(groups.items()), 1):
        items.sort()
        res = {"mae": ([], []), "mse": ([], []), "conflict": ([], [])}
        seeds = []

        for sd, name in items:
            seeds.append(sd)
            for path, k in ((normal_path, 0), (method_path, 1)):
                mae, mse = load_pred_metrics(os.path.join(path, name, "test.npz"))
                cr = load_conflict_ratio(os.path.join(path, name, conflict_name))
                res["mae"][k].append(mae)
                res["mse"][k].append(mse)
                res["conflict"][k].append(cr)

        n = len(items)
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(groups)}] Group: bs={bs}, pl={pl}  (配对样本数 n={n})")

        if n < 2:
            print("  样本数 < 2，无法进行 t-test")
            print(f"{'='*60}")
            continue

        seeds_arr = np.asarray(seeds)
        ok_any = False

        # 常规三项指标
        for label, key in (("MAE", "mae"), ("MSE", "mse"),
                           ("Conflict ratio", "conflict")):
            ok = paired_test_and_print(label, seeds_arr,
                                       res[key][0], res[key][1])
            ok_any = ok_any or ok

        # 条件 MAE：仅保留 method 的 conflict ratio < normal 的 seed
        cr_n = np.asarray(res["conflict"][0], float)
        cr_m = np.asarray(res["conflict"][1], float)
        mae_n = np.asarray(res["mae"][0], float)
        mae_m = np.asarray(res["mae"][1], float)

        with np.errstate(invalid="ignore"):
            cond_mask = (cr_m < cr_n)  # nan 比较结果为 False，自动被排除
        n_cond = int(cond_mask.sum())
        print(f"  [条件筛选] method conflict ratio < normal 的 seed 数 = {n_cond}/{n}")

        ok = paired_test_and_print("Conditional MAE (conflict ratio 降低的实验)",
                                   seeds_arr[cond_mask],
                                   mae_n[cond_mask], mae_m[cond_mask])
        ok_any = ok_any or ok

        n_valid += int(ok_any)
        print(f"{'='*60}")

    print(f"\n[检查] 总结: 共 {len(groups)} 组, 其中 {n_valid} 组完成了 t-test")

def plot_train_loss_compare_by_step(normal_loss_npz_path1, method_loss_npz_path2, epoch_range=(0, 1)):
    """
    按step打印train loss，只画指定epoch范围内的steps。
    epoch_range: 左闭右开的epoch区间，例如 (0, 1) 表示第1个epoch，(0, 3) 表示前3个epoch，(2, 5) 表示第3~5个epoch
    """
    plt.figure(figsize=(8, 5))
    for path, label in zip([normal_loss_npz_path1, method_loss_npz_path2], ["normal", "pcgrad"]):
        with np.load(path, allow_pickle=True) as data:
            step_losses = np.asarray(data["step_train_loss"]).squeeze()
            boundaries = np.asarray(data["epoch_boundaries"]).astype(int).squeeze()
        starts = np.concatenate([[0], boundaries[:-1]])

        ep_start, ep_end = epoch_range
        ep_end = min(ep_end, len(boundaries))
        s, e = starts[ep_start], boundaries[ep_end - 1]  # 范围内第一个step到最后一个step
        plt.plot(np.arange(s, e), step_losses[s:e], label=label)

    plt.xlabel("Step")
    plt.ylabel("Train Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

