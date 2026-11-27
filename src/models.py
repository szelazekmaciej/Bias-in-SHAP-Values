import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import re
import zlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score, cohen_kappa_score,
    f1_score, roc_auc_score, average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

LABEL_MAP = {"NO": 0, "SI": 1}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
IR_RE = re.compile(r"IR_(\d+)_subset_(\d+)\.csv$", re.IGNORECASE)

POLY_DEGREE = 2
VALIDATION_SIZE = 0.10
MIN_MINORITY_FOR_SEARCH = 5


def deterministic_seed(dataset: str, ir: int, subset: int, salt: str = "") -> int:
    key = f"{dataset}|IR_{ir}|subset_{subset}|{salt}".encode("utf-8")
    return zlib.crc32(key) % (2**31 - 1)


GRIDS = {
    "rf":   [{"n_estimators": n, "min_samples_leaf": leaf, "max_depth": depth}
             for n in (100, 200) for leaf in (1, 3, 5, 10, 20)
             for depth in (None, 4, 8)],
    "xgb":  [{"n_estimators": n, "max_depth": d, "learning_rate": lr,
              "min_child_weight": mcw, "reg_lambda": lam}
             for n in (150, 50, 300)
             for d, lr in ((4, 0.05), (3, 0.05), (6, 0.05), (15, 0.05), (15, 0.10), (2, 0.05))
             for mcw in (1, 5) for lam in (1, 10)],
    "mlp":  [{"lr": 1e-3, "epochs": 100}, {"lr": 1e-4, "epochs": 300}],
    "poly": [{"C": 1e-3}, {"C": 1e-4}, {"C": 1e-5}, {"C": 1e-2}, {"C": 1e-1}, {"C": 1.0}],
}


def _base_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["SITUACION", "ID_PACIENTE"])


def prep_default(df):
    X = _base_features(df)
    y = df["SITUACION"].map(LABEL_MAP).astype(int)
    return X, y, df["ID_PACIENTE"]


def prep_forest(df):
    X = _base_features(df)
    drop = [c for c in ("Soil_Type20", "Soil_Type33") if c in X.columns]
    if drop:
        X = X.drop(columns=drop)
    constant_cols = X.columns[X.nunique(dropna=False) <= 1]
    if len(constant_cols):
        X = X.drop(columns=constant_cols)
    y = df["SITUACION"].map(LABEL_MAP).astype(int)
    return X, y, df["ID_PACIENTE"]


def prep_covid(df):
    X_num = df[["EDAD"]].astype("float32").rename(columns={"EDAD": "AGE"})
    X_cat = pd.get_dummies(
        df.drop(columns=["SITUACION", "EDAD", "pauta", "ID_PACIENTE"]),
        drop_first=True, dtype=np.float32,
    )
    X = pd.concat([X_num, X_cat], axis=1)
    y = df["SITUACION"].map(LABEL_MAP).astype(int)
    return X, y, df["ID_PACIENTE"]


PREP = {
    "diabetes": prep_default,
    "mammography": prep_default,
    "satimage": prep_default,
    "forest": prep_forest,
    "covid": prep_covid,
}
NUMERIC_COLS_TO_SCALE = {"covid": ["AGE"]}


def build_sklearn_model(model_key: str, params: dict, y_tr):
    if model_key == "rf":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            min_samples_leaf=params.get("min_samples_leaf", 1),
            max_depth=params.get("max_depth"), n_jobs=1,
            class_weight="balanced", random_state=42,
        )
    if model_key == "xgb":
        n_pos = int(np.sum(y_tr == 1))
        return XGBClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            learning_rate=params["learning_rate"], subsample=0.8, colsample_bytree=0.8,
            objective="binary:logistic", eval_metric="logloss", n_jobs=1, random_state=42,
            min_child_weight=params.get("min_child_weight", 1),
            reg_lambda=params.get("reg_lambda", 1),
            scale_pos_weight=(len(y_tr) - n_pos) / max(n_pos, 1),
        )
    if model_key == "poly":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
            ("clf", LogisticRegression(
                penalty="l2", solver="lbfgs", C=params["C"], max_iter=5000,
                class_weight="balanced", random_state=42,
            )),
        ])
    raise ValueError(model_key)


def build_mlp(input_dim: int, lr: float):
    inputs = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.Dense(128, activation="relu")(inputs)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    return model


def mlp_class_weight(y_tr):
    classes = np.array([0, 1])
    return dict(zip(classes, compute_class_weight("balanced", classes=classes, y=np.asarray(y_tr))))


def fit_model_only(model_key, dataset, params, X_tr, y_tr, seed):
    if model_key in {"rf", "xgb"}:
        model = build_sklearn_model(model_key, params, y_tr.values)
        model.fit(X_tr, y_tr)
        return model
    if model_key == "mlp":
        tf.random.set_seed(seed)
        model = build_mlp(X_tr.shape[1], lr=params["lr"])
        model.fit(X_tr.values, y_tr.values, epochs=params["epochs"],
                  batch_size=32, verbose=0, class_weight=mlp_class_weight(y_tr.values))
        return model
    if model_key == "poly":
        scaler = StandardScaler().fit(X_tr.values)
        X_scaled = scaler.transform(X_tr.values)
        poly = PolynomialFeatures(degree=POLY_DEGREE, include_bias=False).fit(X_scaled)
        clf = LogisticRegression(penalty="l2", solver="lbfgs", C=params["C"],
                                 max_iter=5000, class_weight="balanced", random_state=42)
        clf.fit(poly.transform(X_scaled), y_tr)
        poly_names = list(poly.get_feature_names_out(X_tr.columns))
        return {"scaler": scaler, "poly": poly, "clf": clf, "poly_names": poly_names}
    raise ValueError(model_key)


def fit_predict_proba(model_key, dataset, params, X_tr, y_tr, X_full, seed):
    if model_key == "mlp":
        tf.random.set_seed(seed)
        model = build_mlp(X_tr.shape[1], lr=params["lr"])
        model.fit(X_tr.values, y_tr.values, epochs=params["epochs"],
                  batch_size=32, verbose=0, class_weight=mlp_class_weight(y_tr.values))
        return model.predict(X_full.values, verbose=0)[:, 1]
    model = build_sklearn_model(model_key, params, y_tr.values)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_full)[:, 1]


def inner_select_params(model_key, dataset, X_tr, y_tr, seed):
    grid = GRIDS[model_key]
    minority = min((y_tr == 0).sum(), (y_tr == 1).sum())
    if len(grid) == 1 or minority < MIN_MINORITY_FOR_SEARCH:
        return grid[0], False

    idx = np.arange(len(y_tr))
    idx_fit, idx_val = train_test_split(
        idx, test_size=VALIDATION_SIZE, stratify=y_tr.values, random_state=seed,
    )
    X_fit, y_fit = X_tr.iloc[idx_fit], y_tr.iloc[idx_fit]
    X_val, y_val = X_tr.iloc[idx_val], y_tr.iloc[idx_val]

    best_params, best_score = grid[0], -1.0
    for params in grid:
        try:
            proba_val = fit_predict_proba(model_key, dataset, params, X_fit, y_fit, X_val, seed)
            score = roc_auc_score(y_val, proba_val)
        except Exception:
            score = -1.0
        if score > best_score:
            best_score, best_params = score, params
    return best_params, True


def compute_split_metrics(y_true, y_pred, y_proba, train_mask, test_mask) -> dict:
    out = {}
    fns = {
        "BalancedAccuracy": balanced_accuracy_score, "Accuracy": accuracy_score,
        "CohensKappa": cohen_kappa_score, "F1": f1_score, "ROC_AUC": roc_auc_score,
        "PR_AUC": average_precision_score,
    }
    score_based = {"ROC_AUC", "PR_AUC"}
    for tag, mask in (("train", train_mask), ("test", test_mask)):
        yt, yp, ypr = y_true[mask], y_pred[mask], y_proba[mask]
        for name, fn in fns.items():
            try:
                out[f"{tag}_{name}"] = fn(yt, ypr) if name in score_based else fn(yt, yp)
            except ValueError:
                out[f"{tag}_{name}"] = np.nan
    return out
