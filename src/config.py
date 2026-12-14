RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODEL_DIR = "outputs/models"
FIG_DIR = "outputs/figures"

TELEMETRY_CSV = f"{RAW_DIR}/PdM_telemetry.csv"
ERRORS_CSV = f"{RAW_DIR}/PdM_errors.csv"
FAILURES_CSV = f"{RAW_DIR}/PdM_failures.csv"
MACHINES_CSV = f"{RAW_DIR}/PdM_machines.csv"
MAINT_CSV = f"{RAW_DIR}/PdM_maint.csv"

ID_COL = "machineID"
TIME_COL = "datetime"
LABEL_COL = "failure_within_24h"

SENSOR_COLS = ["volt", "rotate", "pressure", "vibration"]
ERROR_COL = "errorID"
MAINT_COL = "comp"
STATIC_CAT_COL = "model"
STATIC_NUM_COL = "age"

HORIZON_SECONDS = 24 * 3600
WINDOWS = [3600, 6 * 3600, 24 * 3600]
INCLUDE_ERROR_FEATURES = True
INCLUDE_MAINT_FEATURE = True

TRAIN_FRACTION = 0.8
MASTER = "local[2]"
SEED = 42
RF_TREES = 100
RF_MAX_DEPTH = 8
LR_MAX_ITER = 100