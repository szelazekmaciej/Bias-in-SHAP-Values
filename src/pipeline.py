import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as C
from models import (
    PREP, NUMERIC_COLS_TO_SCALE, INV_LABEL_MAP, LABEL_MAP, IR_RE,
    deterministic_seed, inner_select_params, fit_model_only, compute_split_metrics,
)
from explainers import (
    explain_native, explain_kernelshap, predict_proba_full,
    proportional_sample_idx, aggregate_poly_shap_to_original,
)
from stability import tree_stability, param_vector, vmp_by_ir

META_COLS = {"PATIENT_ID", "Real_class", "Predicted_class", "Model_Output", "split"}


def list_resamples(dataset):
    paths = sorted(C.data_dir(dataset).glob("IR_*_subset_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No IR_<ir>_subset_<s>.csv files in {C.data_dir(dataset)}")
    return paths


def ir_subset(path):
    m = IR_RE.search(Path(path).name)
    return int(m.group(1)), int(m.group(2))


def load_split(dataset, csv_path):
    X_raw, y, ids = PREP[dataset](pd.read_csv(csv_path))
    ir, subset = ir_subset(csv_path)
    split_seed = deterministic_seed(dataset, ir, subset, salt="split")
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=C.TEST_SIZE, stratify=y.values,
                                      random_state=split_seed)
    train_mask = np.zeros(len(y), dtype=bool); train_mask[idx_tr] = True
    test_mask = np.zeros(len(y), dtype=bool); test_mask[idx_te] = True
    return X_raw, y, ids, ir, subset, train_mask, test_mask


class Prep:

    def __init__(self, dataset, model_key, X_raw_train):
        self.cols = list(X_raw_train.columns)
        num = [] if model_key == "poly" else NUMERIC_COLS_TO_SCALE.get(dataset, [])
        self.num = num
        self.scaler = StandardScaler().fit(X_raw_train[num]) if num else None

    def __call__(self, X_raw):
        X = X_raw.reindex(columns=self.cols, fill_value=0)
        if self.scaler is not None:
            X = X.copy()
            X[self.num] = self.scaler.transform(X[self.num])
        return X


def save_shap_parquet(shap_arr, feat_names, ids, y_true, pred, proba, split_labels, out_path):
    for c_idx in (0, 1):
        df = pd.DataFrame(shap_arr[:, :, c_idx], columns=feat_names)
        df["PATIENT_ID"] = ids
        df["Real_class"] = pd.Series(y_true).map(INV_LABEL_MAP).values
        df["Predicted_class"] = pd.Series(pred).map(INV_LABEL_MAP).values
        df["Model_Output"] = proba
        df["split"] = split_labels
        df.to_parquet(Path(f"{out_path}_class{c_idx}.parquet"), index=False)


def fit_for(dataset, model_key, ir, subset, X_tr, y_tr):
    params, searched = inner_select_params(
        model_key, dataset, X_tr, y_tr, deterministic_seed(dataset, ir, subset, salt=f"select_{model_key}"))
    model = fit_model_only(model_key, dataset, params, X_tr, y_tr,
                           deterministic_seed(dataset, ir, subset, salt=f"fit_{model_key}"))
    return model, params, searched


def tmp_dir(dataset):
    return C.results_dir(dataset) / "_tmp_reserved"


def reserved_paths(dataset, ir, model_key):
    base = tmp_dir(dataset) / f"{dataset}_ir{ir}_{model_key}"
    return Path(f"{base}.joblib"), Path(f"{base}.keras")


def fit_reserved(dataset, csv_path, model_key, bg_cap):
    X_raw, y, _, ir, subset, train_mask, _ = load_split(dataset, csv_path)
    prep = Prep(dataset, model_key, X_raw.loc[train_mask])
    X_tr, y_tr = prep(X_raw.loc[train_mask]), y.loc[train_mask]
    model, *_ = fit_for(dataset, model_key, ir, subset, X_tr, y_tr)
    bg_idx = proportional_sample_idx(y_tr, bg_cap, deterministic_seed(dataset, ir, subset, salt="abl_B"))
    bundle = {"prep": prep, "B_raw": X_raw.loc[train_mask].iloc[bg_idx]}
    jpath, kpath = reserved_paths(dataset, ir, model_key)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    if model_key == "mlp":
        model.save(kpath)
    else:
        bundle["model"] = model
    joblib.dump(bundle, jpath)


def load_reserved(dataset, ir, model_key):
    jpath, kpath = reserved_paths(dataset, ir, model_key)
    bundle = joblib.load(jpath)
    if model_key == "mlp":
        import tensorflow as tf
        bundle["model"] = tf.keras.models.load_model(kpath)
    return bundle


def predicted_class_mean_abs(model_key, dataset, model, prep, bg_raw, ex_raw):
    X_bg, X_ex = prep(bg_raw), prep(ex_raw)
    shap_arr, feats = explain_native(model_key, dataset, model, X_bg, X_ex)
    pred = (predict_proba_full(model_key, model, X_ex) >= C.THRESHOLD).astype(int)
    chosen = pd.DataFrame(shap_arr[np.arange(len(pred)), :, pred], columns=feats)
    if model_key == "poly":
        chosen = aggregate_poly_shap_to_original(chosen)
    return chosen.abs().mean()


def ablation_cells(dataset, model_key, ir, subset, model_k, prep_k, X_raw, y, train_mask, abl):
    M = load_reserved(dataset, ir, model_key)
    seed = deterministic_seed(dataset, ir, subset, salt="abl")
    ex_raw = X_raw.iloc[proportional_sample_idx(y, abl["n_explain"], seed)]
    y_tr = y.loc[train_mask]
    Bk_raw = X_raw.loc[train_mask].iloc[proportional_sample_idx(y_tr, abl["bg_cap"], seed + 1)]
    models = {"fixed": (M["model"], M["prep"]), "retrained": (model_k, prep_k)}
    bgs = {"fixed": M["B_raw"], "resample": Bk_raw}
    recs = []
    for ms, (mdl, prep) in models.items():
        for bs, bg in bgs.items():
            s = predicted_class_mean_abs(model_key, dataset, mdl, prep, bg, ex_raw)
            recs += [{"Dataset": dataset, "ModelFamily": model_key, "IR": ir, "Subset": subset,
                      "Cell": f"{ms}_{bs}", "Explainer": "native", "Feature": f, "shapMean": float(v)}
                     for f, v in s.items()]
    return recs


def process_subset(dataset, csv_path, model_key, kernelshap_cfg=None, ablation_cfg=None):
    shap_dir = C.shap_dir(dataset)
    X_raw, y, ids, ir, subset, train_mask, test_mask = load_split(dataset, csv_path)
    split_labels = np.where(train_mask, "train", "test")
    prep = Prep(dataset, model_key, X_raw.loc[train_mask])
    X_model = prep(X_raw)
    X_tr, y_tr = X_model.loc[train_mask], y.loc[train_mask]

    t0 = time.perf_counter()
    model_obj, params, searched = fit_for(dataset, model_key, ir, subset, X_tr, y_tr)
    proba_full = predict_proba_full(model_key, model_obj, X_model)
    pred_full = (proba_full >= C.THRESHOLD).astype(int)

    metrics = compute_split_metrics(y.values, pred_full, proba_full, train_mask, test_mask)
    metrics.update({
        "Dataset": dataset, "File": Path(csv_path).name, "Model": model_key, "IR": ir, "Subset": subset,
        "hyperparams": str(params), "grid_searched": searched, "threshold": C.THRESHOLD,
        "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
        "pos_train": int(y_tr.sum()), "pos_test": int(y.loc[test_mask].sum()),
    })

    if model_key in {"rf", "xgb"}:
        metrics["PCS"], metrics["Jaccard_PCS"] = tree_stability(model_key, model_obj, X_tr.loc[y_tr == 1])
    else:
        vec = param_vector(model_key, model_obj, list(X_tr.columns))
        metrics["Within_VMP"] = float(np.var(vec.drop("(intercept)", errors="ignore")))
        metrics["_params"] = vec

    shap_arr, feat_names = explain_native(model_key, dataset, model_obj, X_tr, X_model)
    save_shap_parquet(shap_arr, feat_names, ids.values, y.values, pred_full, proba_full, split_labels,
                      shap_dir / f"{model_key}_shap_ir{ir}_subset{subset}")

    if kernelshap_cfg is not None:
        seed_ks = deterministic_seed(dataset, ir, subset, salt=f"ks_{model_key}")
        ex_idx = proportional_sample_idx(y, kernelshap_cfg["n_explain"], seed_ks)
        bg = X_tr.iloc[proportional_sample_idx(y_tr, kernelshap_cfg["n_background"], seed_ks + 1)]
        X_ex = X_model.iloc[ex_idx]
        meta = (ids.values[ex_idx], y.values[ex_idx], pred_full[ex_idx], proba_full[ex_idx], split_labels[ex_idx])
        sv_ks, fn_ks = explain_kernelshap(model_key, model_obj, bg, X_ex, nsamples=kernelshap_cfg["nsamples"])
        save_shap_parquet(sv_ks, fn_ks, *meta, shap_dir / f"{model_key}_kernelshap_ir{ir}_subset{subset}")
        sv_np, fn_np = explain_native(model_key, dataset, model_obj, bg, X_ex)
        save_shap_parquet(sv_np, fn_np, *meta, shap_dir / f"{model_key}_nativepaired_ir{ir}_subset{subset}")
        metrics["kernelshap_n_explain"] = len(ex_idx)
    else:
        metrics["kernelshap_n_explain"] = 0

    if ablation_cfg is not None:
        metrics["_ablation"] = ablation_cells(dataset, model_key, ir, subset, model_obj, prep,
                                              X_raw, y, train_mask, ablation_cfg)
    metrics["total_seconds"] = time.perf_counter() - t0
    return metrics


def partial_dir(dataset):
    return C.results_dir(dataset) / "_partial"


def _task(dataset, csv, model_key, ks_cfg, abl_cfg):
    part = partial_dir(dataset) / f"{model_key}_{csv.stem}.joblib"
    if part.exists():
        return "skipped"
    try:
        joblib.dump(process_subset(dataset, csv, model_key, ks_cfg, abl_cfg), part)
        return "ok"
    except Exception as e:
        print(f"[FAILED] {dataset} {model_key} {csv.name}: {type(e).__name__}: {e}", flush=True)
        return "failed"


def run_reserved(dataset, model_key, n_jobs=8, ablation=C.ABLATION):
    tasks = [p for p in list_resamples(dataset) if ir_subset(p)[1] == 1
             and not reserved_paths(dataset, ir_subset(p)[0], model_key)[0].exists()]
    Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(fit_reserved)(dataset, p, model_key, ablation["bg_cap"]) for p in tasks)
    print(f"[{dataset} / {model_key}] reserved models ready ({len(tasks)} fitted now)", flush=True)


def run_subsets(dataset, model_key, n_jobs=8, kernelshap=C.KERNELSHAP, ablation=C.ABLATION,
                max_subsets_per_ir=None):
    C.shap_dir(dataset).mkdir(parents=True, exist_ok=True)
    partial_dir(dataset).mkdir(parents=True, exist_ok=True)
    tasks = []
    for p in list_resamples(dataset):
        ir, sub = ir_subset(p)
        if max_subsets_per_ir and sub > max_subsets_per_ir:
            continue
        ks_cfg = kernelshap if kernelshap and sub <= kernelshap["n_subsets"] else None
        abl_cfg = ablation if ablation and 2 <= sub <= 1 + ablation["n_subsets"] else None
        tasks.append((dataset, p, model_key, ks_cfg, abl_cfg))
    done = {"ok": 0, "skipped": 0, "failed": 0}
    t0 = time.time()
    for i, status in enumerate(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
            delayed(_task)(*t) for t in tasks), 1):
        done[status] += 1
        if i % 50 == 0 or i == len(tasks):
            print(f"[{dataset} / {model_key}] {i}/{len(tasks)} {done} {(time.time() - t0) / 60:.1f} min", flush=True)
    return done


def export_sorted_order_values(dataset, model_key, out_dir):
    written = []
    for explainer, suffix in (("shap", ""), ("kernelshap", "_kernelshap"), ("nativepaired", "_nativepaired")):
        rows = []
        for p0 in sorted(C.shap_dir(dataset).glob(f"{model_key}_{explainer}_ir*_subset*_class0.parquet")):
            ir, subset = (int(x) for x in p0.stem.split("_ir")[1].split("_class")[0].split("_subset"))
            X = load_pred_class(C.shap_dir(dataset), model_key, explainer, ir, subset)
            if X is None:
                print(f"[WARN] {model_key}/{explainer} IR{ir} subset{subset}: missing a class file")
                continue
            a = X.abs()
            row = pd.DataFrame({"shapMean": a.mean(), "shapStd": a.std(), "shapSum": a.sum()})
            row.index.name = "feature"
            row = row.reset_index()
            row["subset"] = f"list_ir_{ir}_subset_{subset}"
            row["imbalance_ratio"] = f"list_ir_{ir}"
            rows.append(row)
        if rows:
            out = out_dir / f"sorted_orderValuesScore_{model_key}{suffix}.csv"
            pd.concat(rows, ignore_index=True).to_csv(out)
            written.append(out)
    return written


def load_pred_class(shap_dir, model_key, explainer, ir, subset):
    dfs = []
    for c in (0, 1):
        p = Path(shap_dir) / f"{model_key}_{explainer}_ir{ir}_subset{subset}_class{c}.parquet"
        if not p.exists():
            return None
        df = pd.read_parquet(p)
        df["shapClass"] = c
        dfs.append(df)
    d = pd.concat(dfs, ignore_index=True)
    d = d[d["Predicted_class"].map(LABEL_MAP) == d["shapClass"]].sort_values("PATIENT_ID")
    X = d[[c for c in d.columns if c not in META_COLS | {"shapClass"}]]
    if model_key == "poly" and explainer in ("shap", "nativepaired"):
        X = aggregate_poly_shap_to_original(X)
    return X.set_index(d["PATIENT_ID"].values)


def shap_order_score(sorted_values: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ir_tag, sub_tag), g in sorted_values.groupby(["imbalance_ratio", "subset"], sort=False):
        rows.append({"imbalanceRatio": ir_tag, "Subset": sub_tag, "Indicator": "orderMean",
                     "Sorted_Features": g.sort_values("shapMean", ascending=False, kind="stable").feature.tolist()})
    return pd.DataFrame(rows)


def finalize(dataset, model_key, clean=True):
    out = C.results_dir(dataset)
    parts = sorted(partial_dir(dataset).glob(f"{model_key}_*.joblib"))
    results = [joblib.load(p) for p in parts]
    if not results:
        raise RuntimeError(f"No finished resamples for {dataset} / {model_key}")

    vecs, abl = {}, []
    for r in results:
        if "_params" in r:
            vecs.setdefault(r["IR"], []).append((r["Subset"], r.pop("_params")))
        abl += r.pop("_ablation", [])
    by_ir, contrib = [], {}
    for ir, v in sorted(vecs.items()):
        vmp, per = vmp_by_ir(v)
        contrib.update({(ir, s): c for s, c in per.items()})
        by_ir.append({"Model": model_key, "IR": ir, "VMP": vmp})
    for r in results:
        if (r["IR"], r["Subset"]) in contrib:
            r["VMP_contrib"] = contrib[(r["IR"], r["Subset"])]

    metrics = pd.DataFrame(results).sort_values(["IR", "Subset"])
    metrics.to_csv(out / f"metrics_{model_key}.csv", index=False)
    ind_cols = [c for c in ("PCS", "Jaccard_PCS", "Within_VMP", "VMP_contrib") if c in metrics]
    metrics[["Model", "IR", "Subset"] + ind_cols].to_csv(out / f"stability_{model_key}.csv", index=False)
    mean_cols = [c for c in ("PCS", "Jaccard_PCS", "Within_VMP") if c in metrics]
    stab = metrics.groupby(["Model", "IR"])[mean_cols].mean().reset_index()
    stab["n_subsets"] = metrics.groupby("IR").size().values
    if by_ir:
        stab = stab.merge(pd.DataFrame(by_ir), on=["Model", "IR"], how="left")
    stab.to_csv(out / f"stability_by_IR_{model_key}.csv", index=False)

    export_sorted_order_values(dataset, model_key, out)
    sv = pd.read_csv(out / f"sorted_orderValuesScore_{model_key}.csv", index_col=0)
    shap_order_score(sv).to_csv(out / f"shap_orderScore_{model_key}.csv", index=False)
    if abl:
        pd.DataFrame(abl).to_csv(out / f"ablation_replicates_{model_key}.csv", index=False)

    if clean:
        for p in parts:
            p.unlink()
        for p in tmp_dir(dataset).glob(f"{dataset}_ir*_{model_key}.*"):
            p.unlink()
        for d in (partial_dir(dataset), tmp_dir(dataset)):
            if d.exists() and not any(d.iterdir()):
                shutil.rmtree(d)
    print(f"[{dataset} / {model_key}] {len(metrics)} resamples, {len(abl)} ablation rows -> {out}", flush=True)
    return metrics
