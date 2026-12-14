import train
import config as cfg
import shutil
import os
import analysis_utils

seeds = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
batch_sizes = [8, 128]
output_lens = [24, 96]

exp_name = "dropout_off_pcgrad_pair_condition_longerInputLen"
os.makedirs(f"{cfg.OUTPUT_DIR}/{exp_name}", exist_ok=True)
shutil.copy2("config.py", f"{cfg.OUTPUT_DIR}/{exp_name}/config.py")

for h in seeds:
    for i in batch_sizes:
        for j in output_lens:

            #normal_exp_dirr = f"E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd{h}bs{i}pl{j}"
            #first_target_window = analysis_utils.compute_conflict_loss_correlation_sliding(f"{normal_exp_dirr}/loss.npz", f"{normal_exp_dirr}/conflict.npz")["first_target_window"]
            #if first_target_window == None:
            #    continue
            #target_epoch=analysis_utils.get_val_loss_len(f"{normal_exp_dirr}/loss.npz") - 10 - 1 
        
            cfg.SEED = h
            cfg.BATCH_SIZE = i
            cfg.PRED_LEN = j
            cfg.OUTPUT_DIR = f"output/{exp_name}/sd{h}bs{i}pl{j}"
            print(f"\n{'='*60}")
            print(f"exp: seed={h}, batch size={i}, pred len={j}")
            print(f"\n{'='*60}")
            #train.gradient_alignment(ga_method="pcgrad", first_target_window=first_target_window)
            train.gradient_alignment(ga_method="pcgrad")
            #train.normal()