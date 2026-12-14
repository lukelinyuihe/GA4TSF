import analysis_utils
import config as cfg
import numpy as np

all_files = analysis_utils.get_npz_files("output/dropout_off_pcgrad_pair_flat_requeue1")
test_files = [f for f in all_files if "test.npz" in f]
loss_files = [f for f in all_files if "loss.npz" in f]
conflict_files = [f for f in all_files if "conflict.npz" in f]

#for f in test_files:
#   analysis_utils.print_test_metrics(f)

#for f in conflict_files:
#    analysis_utils.print_dot_stats(f)

#for f, f1 in zip(loss_files, conflict_files):
#    analysis_utils.print_conflict_loss_correlation(f, f1)

#for f, f1 in zip(loss_files, conflict_files):
#    analysis_utils.compute_conflict_loss_correlation_sliding(f, f1)

#analysis_utils.aggregate_and_plot_sliding_correlations(loss_files, conflict_files, steps=100, method="sample", align="end")

#analysis_utils.compare_npz("D:/output/dropout_on/randomness=diff/normal1(sample_grad)/sd42bs8pl24/conflict.npz" ,"D:/output/dropout_on/randomness=diff/pcgrad(ftw_normal1)/sd42bs8pl24/conflict.npz")

#analysis_utils.plot_conflict_compare("D:/output/dropout_off_pcgrad_pair_flat/sd1bs8pl24/loss.npz", 
#                                     "output/dropout_off_pcgrad_pair_flat_requeue1/sd1bs8pl24/loss.npz",
#                                     "D:/output/dropout_off_pcgrad_pair_flat/sd1bs8pl24/conflict.npz", 
#                                    "output/dropout_off_pcgrad_pair_flat_requeue1/sd1bs8pl24/conflict.npz")

#analysis_utils.plot_train_loss_compare_by_step("output/dropout_off_pcgrad_pair_flat_requeue1/sd1bs8pl24/loss.npz", 
#                                    "output/dropout_off_pcgrad_pair_flat_requeue1/sd1bs8pl24/loss.npz", (0,1))

#analysis_utils.print_detailed_test_metrics("E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd1bs128pl24/test.npz", 
#                                           "output/pcgrad_pair0(norm_control)(te_normal1)(more_seeds)/sd1bs128pl24/test.npz", 
#                                           10, ["t2m1"])

#analysis_utils.plot_sample_conflict("E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd1bs128pl24/loss.npz", 
#                     "E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd1bs128pl24/loss.npz", 
#                     "E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd1b128pl24/conflict.npz", 
#                     "E:/output/dropout_off/normal1(sample_grad)(more_seeds)/sd1bs128pl24/conflict.npz", 
#                    ["t2m1_q10", "t2m2_q10"], 10, [1,2])

#analysis_utils.plot_old_new_norm_ratio_compare("output/test_extreme_norm_control/sd1bs128pl24/conflict.npz", 
#                                        "output/test_extreme_norm_control/sd1bs128pl24/conflict.npz")

#analysis_utils.plot_step_align_count_compare("output/dropout_off_pcgrad_pair_flat/sd1bs128pl24/conflict.npz", 
#                                        "output/dropout_off_pcgrad_pair_flat_project1/sd1bs128pl24/conflict.npz",
#                                        step_range=(0,100))

analysis_utils.t_test("D:/output/dropout_off_normal_batch_grad_longerInputLen", 
                      "output/dropout_off_pcgrad_pair_condition_longerInputLen")

