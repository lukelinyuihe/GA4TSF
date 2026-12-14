import torch

# dataset

TRAIN_PATH = "C:\\Users\\yuihe\\Works\\Time Series Forecasting\\Dataset\\8\\all_train_8.csv"
VAL_PATH   = "C:\\Users\\yuihe\\Works\\Time Series Forecasting\\Dataset\\8\\all_val_8.csv"
TEST_PATH  = "C:\\Users\\yuihe\\Works\\Time Series Forecasting\\Dataset\\8\\all_test_8.csv"
TARGET_COL  = "target"     
COV_COLS = ["t2m1", "t2m2"]     
TIMESTAMP_COL = "timestamp"     
INPUT_LEN   = 672 #96             
PRED_LEN    = 24              
STRIDE      = 1              

# model
   
MLP_HIDDEN_DIM_1 = 32              
MLP_HIDDEN_DIM_2 = 16             
MLP_DROPOUT      = 0.1             

# train_normal

BATCH_SIZE   = 8             
LR           = 1e-2             
EPOCHS       = 500             
SEED         = 42 # 42, 26, 91      
PATIENCE     = 10              
LR_FACTOR    = 0.5              
LR_PATIENCE  = 5              
MIN_LR       = 1e-6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"        
OUTPUT_DIR = "output"   
USE_FLAG_INPUT = False # 这是for训练里样本窗口尾部加label用的

# gradient conflict

CONFLICT_UNIT = "pairwise" # pairwise, mean
CONFLICT_LEVEL = "flat" # flat, layer, param
EXTREME_Q = [0.1, 0]

# reorder

CONFLICT_THRESHOLD = 0.3 # take action if conflict ratio larger than n
SCAN_PATIENCE = 20 # (for reorder) take force action if n consecutive steps didn't meet the conditions
REORDER_PUSH_BACK = 5 # (for reorder) push the batch back to n steps if it doesn't meet the conditions

# gradient_alignment

START_HANDLING_EPOCH = 0  # start handling conflict from n'th epoch (1-indexed)
LOOK_BACK = None  # when checking loss delta history of a sample, take the latest n times into account, n=None means all history
LOSS_DELTA_STEPS = 10 # when calculating loss delta, current loss minus by the mean loss of previous n steps
USE_PRIOR_KNOWLEDGE = True # USE_GROUP_BY_LABEL不被这个的值影响，这是设置pcgrad俩俩对齐时，取label不相同的样本对
USE_REQUEUE = False       # True: 用 RequeueBatches（while 手动取 batch）；False: 原 DataLoader
RESAMPLE_PATIENCE = 1     # 每对样本每个epoch最多被放回尾端几次；次数满后这对样本不再对齐
USE_GROUP_BY_LABEL = False # 对齐组梯度