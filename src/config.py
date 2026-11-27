from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO / "_datasets"

DATASETS = {
    "covid": ("SMS", "SMS_code", "SMS"),
    "diabetes": ("Diabetes", "Diabetes_code", "Diabetes"),
    "mammography": ("Mammography", "Mammography_code", "Mammography"),
    "forest": ("Forest", "Forest_code", "Forest"),
    "satimage": ("Satimage", "Satimage_code", "Satimage"),
}
PUBLIC_DATASETS = ["diabetes", "mammography", "forest", "satimage"]

METHODS = ["mlp", "poly", "rf", "xgb"]
METHOD_NAMES = {"mlp": "MLP", "poly": "PLR", "rf": "RF", "xgb": "XGBoost"}
INDICATORS = {"rf": ["PCS", "Jaccard_PCS"], "xgb": ["PCS", "Jaccard_PCS"],
              "mlp": ["VMP", "Within_VMP"], "poly": ["VMP", "Within_VMP"]}

IRS = [1, 2, 3, 4, 5]
IR_LABELS = {1: "1:49", 2: "1:19", 3: "1:9", 4: "3:17", 5: "1:4"}
IR_VALUE = {1: 49.0, 2: 19.0, 3: 9.0, 4: 17 / 3, 5: 4.0}
IR_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd"}

TEST_SIZE = 0.20
THRESHOLD = 0.5

KERNELSHAP = {"n_background": 100, "n_explain": 200, "nsamples": None, "n_subsets": 50}

ABLATION = {"n_subsets": 50, "n_explain": 500, "bg_cap": 1000}

N_BOOT = 2000
N_PERM = 10000
SEED = 42
TOP_N = range(1, 6)


def data_dir(dataset):
    return DATA_ROOT / DATASETS[dataset][0]


def results_dir(dataset):
    return REPO / DATASETS[dataset][1]


def shap_dir(dataset):
    return results_dir(dataset) / "shap"
