# src/config.py
# Параметри варіанта 5 (Telco Customer Churn)
VARIANT = 5
SURNAME = "babych"

RAW_PATH = "data/raw/train.csv"
RAW_SEP = ","
TARGET = "Churn"
TASK = "classification"
TIME_COL = None
ORDER_BY = None
DROP_COLS = ["customerID"]
MAX_ROWS = 60000

METRIC = "roc_auc"
GATE = 0.30
MARGIN = 0.01

REF_FRAC = 0.4
N_BATCHES = 8
DRIFT = {"kind": "prior", "feature": "Contract",
         "value": "Month-to-month", "start": 5, "step": 0.2}

MODELS = {"logreg": {"C": [0.1, 0.6, 3.0]},
          "hgb": {"learning_rate": [0.05, 0.1], "max_depth": [3, 6]}}

FAIL_RATE = 0.2
PSI_THRESHOLD = 0.2
PSI_BINS = 10
NO_DRIFT_COLS = []
DEGRADATION = 0.10
APPROVAL = "manual"          # "auto" або "manual" (підтвердження в UI)

SEED = VARIANT
EXPERIMENT = f"lab6-v{VARIANT}-{SURNAME}"
MODEL_NAME = f"lab6-v{VARIANT}-{SURNAME}"
MLFLOW_URI = "sqlite:///mlflow.db"