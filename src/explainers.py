import copy

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

NO_ADDITIVITY_CHECK_DATASETS = {"covid"}


def normalize_shap(raw_sv) -> np.ndarray:
    if isinstance(raw_sv, list):
        return np.stack(raw_sv, axis=2)
    if raw_sv.ndim == 2:
        return np.stack([-raw_sv, raw_sv], axis=2)
    if raw_sv.ndim == 3:
        return raw_sv
    raise RuntimeError("Unsupported SHAP output shape")


def float32_safe_forest(rf):
    rf = copy.deepcopy(rf)
    for est in rf.estimators_:
        thr = est.tree_.threshold
        inner = est.tree_.children_left != -1
        t32 = thr[inner].astype(np.float32)
        up = t32.astype(np.float64) > thr[inner]
        t32[up] = np.nextafter(t32[up], np.float32(-np.inf))
        thr[inner] = t32.astype(np.float64)
    return rf


def mlp_logodds_model(model):
    W, b = model.layers[-1].get_weights()
    z = tf.keras.layers.Dense(1, activation=None, name="logodds_head")(model.layers[-2].output)
    lm = tf.keras.Model(model.inputs, z)
    lm.layers[-1].set_weights([W[:, 1:2] - W[:, 0:1], b[1:2] - b[0:1]])
    return lm


def explain_native(model_key, dataset, model_obj, X_background, X_explain):
    if model_key == "rf":
        model_obj = float32_safe_forest(model_obj)
        X_background = X_background.astype(np.float32)
        X_explain = X_explain.astype(np.float32)
    if model_key in {"rf", "xgb"}:
        expl = shap.TreeExplainer(model_obj, data=X_background, feature_perturbation="interventional")
        check_additivity = dataset not in NO_ADDITIVITY_CHECK_DATASETS
        raw_sv = expl.shap_values(X_explain, check_additivity=check_additivity)
        return normalize_shap(raw_sv), list(X_explain.columns)
    if model_key == "mlp":
        expl = shap.DeepExplainer(mlp_logodds_model(model_obj), X_background.values.astype(np.float32))
        raw_sv = expl.shap_values(X_explain.values.astype(np.float32))
        return normalize_shap(np.squeeze(np.asarray(raw_sv), axis=-1)), list(X_explain.columns)
    if model_key == "poly":
        scaler, poly, clf = model_obj["scaler"], model_obj["poly"], model_obj["clf"]
        X_bg_poly = poly.transform(scaler.transform(X_background.values))
        X_ex_poly = poly.transform(scaler.transform(X_explain.values))
        expl = shap.LinearExplainer(clf, X_bg_poly)
        raw_sv = expl.shap_values(X_ex_poly)
        return normalize_shap(raw_sv), model_obj["poly_names"]
    raise ValueError(model_key)


def _predict_fn(model_key, model_obj):
    if model_key in {"rf", "xgb"}:
        return lambda arr: model_obj.predict_proba(arr)
    if model_key == "mlp":
        return lambda arr: model_obj.predict(arr, verbose=0)
    if model_key == "poly":
        scaler, poly, clf = model_obj["scaler"], model_obj["poly"], model_obj["clf"]
        return lambda arr: clf.predict_proba(poly.transform(scaler.transform(arr)))
    raise ValueError(model_key)


def _kernel_output_fn(model_key, model_obj):
    if model_key == "rf":
        return _predict_fn(model_key, model_obj)
    if model_key == "xgb":
        margin = lambda arr: model_obj.predict(arr, output_margin=True)
    elif model_key == "poly":
        scaler, poly, clf = model_obj["scaler"], model_obj["poly"], model_obj["clf"]
        margin = lambda arr: clf.decision_function(poly.transform(scaler.transform(arr)))
    elif model_key == "mlp":
        lm = mlp_logodds_model(model_obj)
        margin = lambda arr: lm.predict(arr.astype(np.float32), verbose=0)[:, 0]
    else:
        raise ValueError(model_key)

    def f(arr):
        m = margin(arr)
        return np.column_stack([-m, m])
    return f


def predict_proba_full(model_key, model_obj, X_full):
    return _predict_fn(model_key, model_obj)(X_full.values)[:, 1]


def explain_kernelshap(model_key, model_obj, X_background, X_explain, nsamples=None):
    f = _kernel_output_fn(model_key, model_obj)
    expl = shap.KernelExplainer(f, X_background.values)
    kwargs = {"silent": True}
    if nsamples is not None:
        kwargs["nsamples"] = nsamples
    raw_sv = expl.shap_values(X_explain.values, **kwargs)
    return normalize_shap(raw_sv), list(X_explain.columns)


def parse_poly_term(term: str):
    return [p.split("^")[0] for p in term.split()]


def aggregate_poly_shap_to_original(shap_poly_df: pd.DataFrame) -> pd.DataFrame:
    terms = {col: parse_poly_term(col) for col in shap_poly_df.columns}
    base_features = sorted({b for bases in terms.values() for b in bases})
    grouped = {bf: pd.Series(0.0, index=shap_poly_df.index) for bf in base_features}
    for col, bases in terms.items():
        for b in bases:
            grouped[b] += shap_poly_df[col] / len(bases)
    return pd.DataFrame(grouped, index=shap_poly_df.index)


def proportional_sample_idx(y, n, seed):
    if n is None or len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    yv = np.asarray(y)
    idx1 = np.flatnonzero(yv == 1)
    n1 = max(1, int(round(n * len(idx1) / len(yv)))) if len(idx1) else 0
    idx0 = np.flatnonzero(yv == 0)
    pick = np.concatenate([rng.choice(idx1, n1, replace=False), rng.choice(idx0, n - n1, replace=False)])
    rng.shuffle(pick)
    return pick
