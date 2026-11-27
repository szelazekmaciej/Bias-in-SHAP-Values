import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata, t as t_dist

import config as C
from config import IRS, IR_LABELS, IR_VALUE, IR_COLORS, METHODS, METHOD_NAMES, INDICATORS

X_IR = np.array([IR_VALUE[i] for i in IRS])
SUB_RE = re.compile(r"ir[_-]?(\d+).*?(?:subset|sub)[_-]?(\d+)")
CELLS = ["fixed_fixed", "fixed_resample", "retrained_fixed", "retrained_resample"]


def stars(p):
    return "" if not np.isfinite(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(order) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])][::-1]
    m, run = len(order), 1.0
    for k, i in enumerate(order):
        run = min(run, p[i] * m / (m - k))
        out[i] = run
    return out


def add_corrections(df, pcol, family_cols=None):
    groups = [df] if not family_cols else [g for _, g in df.groupby(family_cols)]
    for g in groups:
        df.loc[g.index, f"{pcol}_holm"] = holm(g[pcol])
        df.loc[g.index, f"{pcol}_bh"] = bh(g[pcol])
    return df


def mean_ci(x, conf=0.95):
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return (a.mean() if len(a) else np.nan), np.nan, np.nan
    m, se = a.mean(), a.std(ddof=1) / np.sqrt(len(a))
    h = se * t_dist.ppf((1 + conf) / 2, len(a) - 1)
    return m, m - h, m + h


def rho(x, y):
    if np.isnan(y).any() or np.ptp(y) == 0:
        return np.nan
    return spearmanr(x, y)[0]


def ci(boot, alpha=0.05):
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return (np.percentile(b, 100 * alpha / 2), np.percentile(b, 100 * (1 - alpha / 2))) if len(b) else (np.nan, np.nan)


def p_perm(obs, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or not len(null):
        return np.nan
    return (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (len(null) + 1)


def sp_p(r, n):
    if not np.isfinite(r) or abs(r) >= 1:
        return 0.0 if np.isfinite(r) else np.nan
    tt = r * np.sqrt((n - 2) / (1 - r * r))
    return 2 * t_dist.sf(abs(tt), n - 2)


def resample_within_ir(ir_labels, rng):
    idx = []
    for ir in IRS:
        rows = np.flatnonzero(ir_labels == ir)
        if len(rows):
            idx.append(rng.choice(rows, len(rows), replace=True))
    return np.concatenate(idx)


def load_long(path, method):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df.columns = ["feature", "shapMean", "shapStd", "shapSum", "subset", "imbalance_ratio"][: len(df.columns)]
    parsed = df["subset"].astype(str).str.extract(SUB_RE)
    df["IR"] = pd.to_numeric(parsed[0], errors="coerce")
    df["subset"] = pd.to_numeric(parsed[1], errors="coerce")
    df["method"] = method
    return df.dropna(subset=["IR", "subset"]).astype({"IR": int, "subset": int})[
        ["method", "IR", "subset", "feature", "shapMean"]]


def load_shap_long(results_dir, suffix="", methods=METHODS):
    parts = []
    for m in methods:
        p = Path(results_dir) / f"sorted_orderValuesScore_{m}{suffix}.csv"
        if p.exists():
            parts.append(load_long(p, m))
    return pd.concat(parts, ignore_index=True) if parts else None


def top3(long_df):
    return (long_df.assign(a=long_df.shapMean.abs()).groupby("feature").a.mean()
            .sort_values(ascending=False).head(3).index.tolist())


def wide(long_df, method):
    w = long_df[long_df.method == method].pivot_table(index=["IR", "subset"], columns="feature", values="shapMean")
    return w.sort_index()


def performance(metrics, dataset_name, cols=("test_BalancedAccuracy", "test_ROC_AUC", "test_PR_AUC")):
    rows = []
    for ir, g in list(metrics.groupby("IR")) + [("all", metrics)]:
        r = {"dataset": dataset_name, "model": metrics.Model.iloc[0],
             "IR": IR_LABELS.get(ir, ir), "n_subsets": len(g)}
        for c in cols:
            if c in g:
                r[c], r[f"{c}_lo"], r[f"{c}_hi"] = mean_ci(g[c])
        rows.append(r)
    return pd.DataFrame(rows)


def shap_stats_by_ir(long_df, method):
    g = long_df[long_df.method == method].groupby(["IR", "feature"]).shapMean
    out = g.agg(mean="mean", median="median", std="std", var="var",
                iqr=lambda s: s.quantile(0.75) - s.quantile(0.25), n_subsets="count").reset_index()
    out.insert(1, "IR_label", out.IR.map(IR_LABELS))
    return out


def feature_ranking(long_df, method, stat="mean"):
    s = shap_stats_by_ir(long_df, method).pivot(index="feature", columns="IR_label", values=stat)
    s = s[[IR_LABELS[i] for i in IRS if IR_LABELS[i] in s.columns]]
    return s.rank(ascending=False, method="min").astype(int).sort_values(s.columns[-1])


def t3_stat(W, ir_lab):
    means, vars_, xs = [], [], []
    for ir in IRS:
        block = W[ir_lab == ir]
        if len(block) < 2:
            continue
        means.append(block.mean(0))
        vars_.append(block.var(0, ddof=1))
        xs.append(np.full(block.shape[1], IR_VALUE[ir]))
    x, mu, va = np.concatenate(xs), np.concatenate(means), np.concatenate(vars_)
    return spearmanr(x, mu)[0], spearmanr(x, va)[0]


def table3(long_df, feats, method, dataset_name, rng, n_boot=C.N_BOOT, n_perm=C.N_PERM):
    w = wide(long_df, method)
    W, ir_lab = w[feats].to_numpy(), w.index.get_level_values("IR").to_numpy()
    rm, rv = t3_stat(W, ir_lab)
    boot = np.array([t3_stat(W[i], ir_lab[i]) for i in (resample_within_ir(ir_lab, rng) for _ in range(n_boot))])
    perm = np.array([t3_stat(W, rng.permutation(ir_lab)) for _ in range(n_perm)])
    n = len(IRS) * len(feats)
    return pd.DataFrame([{
        "dataset": dataset_name, "method": method, "n_points": n,
        "n_subsets_per_IR": int(pd.Series(ir_lab).value_counts().min()),
        "rho_mean": rm, "rho_mean_lo": ci(boot[:, 0])[0], "rho_mean_hi": ci(boot[:, 0])[1],
        "p_mean_spearman": sp_p(rm, n), "p_mean_perm": p_perm(rm, perm[:, 0]),
        "rho_var": rv, "rho_var_lo": ci(boot[:, 1])[0], "rho_var_hi": ci(boot[:, 1])[1],
        "p_var_spearman": sp_p(rv, n), "p_var_perm": p_perm(rv, perm[:, 1]),
    }])


def per_ir_indicator(v, ir_lab, ind):
    out = []
    for ir in IRS:
        c = v[ir_lab == ir]
        c = c[np.isfinite(c)]
        if ind == "VMP":
            out.append(c.mean() * len(c) / (len(c) - 1) if len(c) > 1 else np.nan)
        else:
            out.append(c.mean() if len(c) else np.nan)
    return np.array(out)


def per_ir_shapvar(W, ir_lab):
    return np.array([W[ir_lab == ir].var(0, ddof=1).mean() if (ir_lab == ir).sum() > 1 else np.nan for ir in IRS])


def stability_and_cooccurrence(stab, long_df, feats, method, dataset_name, rng, n_boot=C.N_BOOT):
    rows_s, rows_c = [], []
    g = stab.set_index(["IR", "Subset"]).sort_index()
    w = wide(long_df, method)
    g_ir = g.index.get_level_values("IR").to_numpy()
    for ind in INDICATORS[method]:
        col = "VMP_contrib" if ind == "VMP" else ind
        if col not in g or g[col].isna().all():
            continue
        v = g[col].to_numpy(float)
        val = per_ir_indicator(v, g_ir, ind)
        boot = [rho(X_IR, per_ir_indicator(v[i], g_ir[i], ind))
                for i in (resample_within_ir(g_ir, rng) for _ in range(n_boot))]
        lo, hi = ci(boot)
        rows_s.append({"dataset": dataset_name, "model": method, "indicator": ind,
                       **{f"IR {IR_LABELS[i]}": x for i, x in zip(IRS, val)},
                       "rho_vs_IR": rho(X_IR, val), "rho_lo": lo, "rho_hi": hi,
                       "p_spearman_n5": sp_p(rho(X_IR, val), 5)})
        w_ = w.loc[w.index.intersection(g.index)]
        vi = g.loc[w_.index, col].to_numpy(float)
        ir_lab = w_.index.get_level_values("IR").to_numpy()
        for fset, cols in (("top3", feats), ("all", list(w_.columns))):
            W = w_[cols].to_numpy()
            sv = per_ir_shapvar(W, ir_lab)
            bb = []
            for _ in range(n_boot):
                i = resample_within_ir(ir_lab, rng)
                bb.append(rho(per_ir_shapvar(W[i], ir_lab[i]), per_ir_indicator(vi[i], ir_lab[i], ind)))
            lo, hi = ci(bb)
            rows_c.append({"dataset": dataset_name, "model": method, "indicator": ind, "features": fset,
                           "rho_shapvar_vs_indicator": rho(sv, val), "rho_lo": lo, "rho_hi": hi,
                           "rho_shapvar_vs_IR": rho(X_IR, sv), "rho_indicator_vs_IR": rho(X_IR, val),
                           **{f"shapvar IR {IR_LABELS[i]}": x for i, x in zip(IRS, sv)},
                           **{f"indicator IR {IR_LABELS[i]}": x for i, x in zip(IRS, val)}})
    return pd.DataFrame(rows_s), pd.DataFrame(rows_c)


def pooled_cooccurrence(co, rng, n_perm=C.N_PERM):
    sv_cols = [f"shapvar IR {IR_LABELS[i]}" for i in IRS]
    ind_cols = [f"indicator IR {IR_LABELS[i]}" for i in IRS]
    rows = []
    for (ind, fset), g in co.groupby(["indicator", "features"]):
        g = g[np.isfinite(g.rho_shapvar_vs_indicator)]
        if g.empty:
            continue
        rs = np.array([rankdata(s) for s in g[sv_cols].to_numpy()])
        ri = np.array([rankdata(v) for v in g[ind_cols].to_numpy()])
        rs, ri = rs - rs.mean(1, keepdims=True), ri - ri.mean(1, keepdims=True)
        obs = g.rho_shapvar_vs_indicator.mean()
        perm = rng.permuted(np.broadcast_to(ri, (n_perm,) + ri.shape), axis=2)
        r = (perm * rs).sum(2) / np.sqrt((rs ** 2).sum(1) * (ri ** 2).sum(1))
        rows.append({"indicator": ind, "features": fset, "n_strata": len(g), "mean_rho": obs,
                     "n_positive": int((g.rho_shapvar_vs_indicator > 0).sum()),
                     "n_negative": int((g.rho_shapvar_vs_indicator < 0).sum()),
                     "p_two_sided": p_perm(obs, r.mean(1))})
    return pd.DataFrame(rows)


def order_matrix(w):
    return np.argsort(-w.to_numpy(), axis=1, kind="stable")


def entropy_from_codes(codes):
    if len(codes) == 0:
        return np.nan
    p = np.bincount(codes) / len(codes)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def take(c, n_eq, rng):
    return c if len(c) <= n_eq else c[rng.choice(len(c), n_eq, replace=False)]


def entropy_analysis(long_df, method, dataset_name, rng, n_boot=C.N_BOOT, n_perm=C.N_PERM, seed=C.SEED):
    rows, trend = [], []
    w = wide(long_df, method)
    order = order_matrix(w)
    ir_lab = w.index.get_level_values("IR").to_numpy()
    n_eq = min(s for s in (int((ir_lab == ir).sum()) for ir in IRS) if s > 0)
    for N in C.TOP_N:
        codes = np.unique(order[:, :N], axis=0, return_inverse=True)[1].ravel()
        boot_rng = np.random.default_rng(seed)
        H = []
        for ir in IRS:
            c = codes[ir_lab == ir]
            n = len(c)
            if n == 0:
                H.append(np.nan)
                continue
            boots = [entropy_from_codes(take(c, n_eq, boot_rng)[boot_rng.choice(n_eq, n_eq, replace=True)])
                     for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            H.append(entropy_from_codes(c) if n == n_eq else
                     np.mean([entropy_from_codes(c[boot_rng.choice(n, n_eq, replace=False)]) for _ in range(200)]))
            rows.append({"dataset": dataset_name, "method": method, "top_n": N, "IR": ir, "IR_label": IR_LABELS[ir],
                         "n_subsets": n, "n_used": n_eq, "H_point": H[-1], "entropy": np.mean(boots),
                         "ci_lower": lo, "ci_upper": hi})
        obs = rho(X_IR, np.array(H))
        null = []
        for _ in range(n_perm):
            lab = rng.permutation(ir_lab)
            null.append(rho(X_IR, np.array([entropy_from_codes(take(codes[lab == ir], n_eq, rng)) for ir in IRS])))
        trend.append({"dataset": dataset_name, "method": method, "top_n": N, "rho_entropy_vs_IR": obs,
                      "p_perm": p_perm(obs, null)})
    return pd.DataFrame(rows), pd.DataFrame(trend)


def entropy_pooled(long_by_dataset, trend, rng, n_perm=C.N_PERM):
    null = {N: np.zeros(n_perm) for N in C.TOP_N}
    n_used = {N: np.zeros(n_perm) for N in C.TOP_N}
    for name, long_df in long_by_dataset.items():
        strata = []
        for m in METHODS:
            w = wide(long_df, m)
            if w.empty:
                continue
            ir_lab = w.index.get_level_values("IR").to_numpy()
            n_eq = min(int((ir_lab == ir).sum()) for ir in IRS if (ir_lab == ir).any())
            order = order_matrix(w)
            for N in C.TOP_N:
                o = trend[(trend.dataset == name) & (trend.method == m) & (trend.top_n == N)]
                if o.empty or not np.isfinite(o.rho_entropy_vs_IR.iloc[0]):
                    continue
                codes = np.unique(order[:, :N], axis=0, return_inverse=True)[1].ravel()
                strata.append((N, codes, ir_lab, n_eq))
        if not strata:
            continue
        base = strata[0][2]
        for b in range(n_perm):
            perm = rng.permutation(len(base))
            for N, codes, ir_lab, n_eq in strata:
                lab = ir_lab[perm]
                r = rho(X_IR, np.array([entropy_from_codes(take(codes[lab == ir], n_eq, rng)) for ir in IRS]))
                if np.isfinite(r):
                    null[N][b] += r
                    n_used[N][b] += 1
    rows = []
    for N in C.TOP_N:
        o = trend[(trend.top_n == N) & np.isfinite(trend.rho_entropy_vs_IR)].rho_entropy_vs_IR
        rows.append({"top_n": N, "n_strata": len(o), "mean_rho": o.mean(),
                     "n_positive": int((o > 0).sum()), "n_negative": int((o < 0).sum()),
                     "p_two_sided": p_perm(o.mean(), null[N] / np.maximum(n_used[N], 1))})
    return pd.DataFrame(rows)


def ablation_D(A):
    ref = A[CELLS.index("retrained_resample")].mean(0)
    return dict(zip(CELLS, (A.std(1, ddof=1) / ref).mean(1)))


def effects(D):
    ff, fr, rf, rr = (D[c] for c in CELLS)
    return {"model_effect": (rf + rr) / 2 - (ff + fr) / 2,
            "background_effect": (fr + rr) / 2 - (ff + rf) / 2,
            "interaction": (rr - rf) - (fr - ff)}


def ablation_analysis(rep, feats, dataset_name, rng, n_boot=C.N_BOOT):
    rows = []
    rep = rep[rep.Explainer == "native"]
    for (fam, ir), g in rep.groupby(["ModelFamily", "IR"]):
        piv = g.pivot_table(index="Subset", columns=["Cell", "Feature"], values="shapMean").dropna()
        if not set(CELLS) <= set(piv.columns.get_level_values(0)) or len(piv) < 3:
            continue
        for fset, cols in (("top3", feats), ("all", sorted(g.Feature.unique()))):
            A = np.stack([piv[c][cols].to_numpy() for c in CELLS])
            D = ablation_D(A)
            boot = pd.DataFrame([effects(ablation_D(A[:, rng.integers(0, A.shape[1], A.shape[1])]))
                                 for _ in range(n_boot)])
            r = {"dataset": dataset_name, "model": fam, "IR": IR_LABELS[ir], "features": fset,
                 "n_subsets": A.shape[1], **{f"D_{c}": D[c] for c in CELLS}}
            for k, v in effects(D).items():
                r[k], (r[f"{k}_lo"], r[f"{k}_hi"]) = v, ci(boot[k])
            rows.append(r)
    return pd.DataFrame(rows)


def ablation_cell_stats(rep):
    g = rep.groupby(["ModelFamily", "IR", "Explainer", "Feature", "Cell"]).shapMean
    out = g.agg(mean="mean", median="median", std="std",
                iqr=lambda s: s.quantile(0.75) - s.quantile(0.25), n_replicates="count").reset_index()
    out["CV"] = out["std"] / out["mean"].abs()
    return out


def ks_rows(shap_dir, method, dataset_name, load_pred_class):
    rows = []
    for p in sorted(Path(shap_dir).glob(f"{method}_kernelshap_ir*_subset*_class0.parquet")):
        ir, sub = (int(x) for x in p.stem.split("_ir")[1].split("_class")[0].split("_subset"))
        k = load_pred_class(shap_dir, method, "kernelshap", ir, sub)
        n = load_pred_class(shap_dir, method, "nativepaired", ir, sub)
        if k is None or n is None:
            continue
        n = n.loc[k.index, k.columns]
        mk, mn = k.abs().mean(), n.abs().mean()
        tk, tn = set(mk.nlargest(3).index), set(mn.nlargest(3).index)
        rows.append({"dataset": dataset_name, "model": method, "IR": IR_LABELS[ir], "Subset": sub,
                     "r_per_row": pearsonr(k.values.ravel(), n.values.ravel())[0],
                     "rho_ranking": spearmanr(mk, mn)[0], "top3_jaccard": len(tk & tn) / len(tk | tn)})
    return pd.DataFrame(rows)


def ks_conclusions(results_dir, feats, method, dataset_name):
    rows = []
    for expl in ("kernelshap", "nativepaired"):
        lg = load_shap_long(results_dir, f"_{expl}", [method])
        if lg is None:
            continue
        w = wide(lg, method)
        W, ir_lab = w[[f for f in feats if f in w.columns]].to_numpy(), w.index.get_level_values("IR").to_numpy()
        rm, rv = t3_stat(W, ir_lab)
        order = order_matrix(w)
        ent = {}
        for N in (1, 3, 5):
            codes = np.unique(order[:, :N], axis=0, return_inverse=True)[1].ravel()
            ent[f"rho_entropy_top{N}_vs_IR"] = rho(X_IR, np.array([entropy_from_codes(codes[ir_lab == ir]) for ir in IRS]))
        rows.append({"dataset": dataset_name, "method": method, "explainer": expl, "rho_mean": rm, "rho_var": rv, **ent})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    stats = [c for c in out.columns if c.startswith("rho")]
    piv = out.pivot_table(index=["dataset", "method"], columns="explainer", values=stats)
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    for c in stats:
        if f"{c}_kernelshap" in piv and f"{c}_nativepaired" in piv:
            k, n = piv[f"{c}_kernelshap"], piv[f"{c}_nativepaired"]
            piv[f"{c}_same_sign"] = (np.sign(k) == np.sign(n)).where(k.notna() & n.notna())
    return piv.reset_index()


def plot_violin(long_df, feats, method, dataset_name, path, ax=None):
    import matplotlib.pyplot as plt
    order_ir, width, gap = [5, 4, 3, 2, 1], 0.12, 0.35
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    gm = long_df[long_df.method == method]
    base = np.arange(len(feats)) * (len(order_ir) * width + gap)
    handles = {}
    for k, ir in enumerate(order_ir):
        pos = base + k * width
        data = [gm[(gm.feature == f) & (gm.IR == ir)].shapMean.to_numpy() for f in feats]
        keep = [i for i, v in enumerate(data) if v.size > 1]
        if not keep:
            continue
        pos, data = pos[keep], [data[i] for i in keep]
        vp = ax.violinplot(data, positions=pos, widths=width * 0.95, showmeans=False,
                           showextrema=False, showmedians=False)
        for b in vp["bodies"]:
            b.set_facecolor(IR_COLORS[ir])
            b.set_alpha(0.55)
            b.set_edgecolor("none")
        handles.setdefault(ir, vp["bodies"][0])
        ax.scatter(pos, [np.nanmedian(v) for v in data], s=12, zorder=3, color=IR_COLORS[ir],
                   edgecolors="k", linewidths=0.3)
    ax.set_xticks(base + (len(order_ir) - 1) * width / 2)
    ax.set_xticklabels(feats, rotation=20, ha="right")
    ax.set_title(METHOD_NAMES[method])
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel("SHAP")
    if own:
        ax.legend([handles[i] for i in order_ir if i in handles], [IR_LABELS[i] for i in order_ir if i in handles],
                  title="IR (pos:neg)", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=True)
        fig.suptitle(f"{dataset_name} SHAP distributions by IR for Top-3 features")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return handles


def plot_entropy(ent, method, dataset_name, path, ax=None):
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    g = ent[ent.method == method]
    for ir in IRS:
        s = g[g.IR == ir].sort_values("top_n")
        ax.errorbar(s.top_n, s.entropy,
                    yerr=[np.maximum(0, s.entropy - s.ci_lower), np.maximum(0, s.ci_upper - s.entropy)],
                    marker="o", linestyle="-", capsize=4, markersize=4, color=IR_COLORS[ir], label=IR_LABELS[ir])
    ax.set_title(METHOD_NAMES[method])
    ax.set_xlabel("Top-N Features")
    ax.set_xticks(list(C.TOP_N))
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_ylabel("Entropy")
    if own:
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[::-1], lab[::-1], title="IRs", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        fig.suptitle(f"{dataset_name} entropy of the top-N SHAP features")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_violin_2x2(long_df, feats, dataset_name, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    handles = {}
    for k, (ax, m) in enumerate(zip(axes.flatten(), METHODS)):
        handles.update(plot_violin(long_df, feats, m, dataset_name, None, ax=ax))
        if k % 2:
            ax.set_ylabel("")
    order_ir = [5, 4, 3, 2, 1]
    fig.suptitle(f"{dataset_name} SHAP distributions by IR for Top-3 features", y=0.99, fontsize=13)
    fig.legend([handles[i] for i in order_ir if i in handles], [IR_LABELS[i] for i in order_ir if i in handles],
               title="IR (pos:neg)", ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.05), frameon=True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_entropy_2x2(ent, dataset_name, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for k, (ax, m) in enumerate(zip(axes.flatten(), METHODS)):
        plot_entropy(ent, m, dataset_name, None, ax=ax)
        if k % 2:
            ax.set_ylabel("")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], title="IRs", ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               frameon=True)
    fig.suptitle(f"{dataset_name} entropy of the top-N SHAP features", y=0.98, fontsize=13)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shap_stats(stats, feats, method, dataset_name, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(IRS))
    for ax, (col, lab) in zip(axes, (("mean", "Mean of mean |SHAP|"), ("var", "Variance of mean |SHAP|"))):
        for f in feats:
            s = stats[stats.feature == f].set_index("IR").reindex(IRS)
            ax.plot(x, s[col], marker="o", label=f)
        ax.set_xticks(x, [IR_LABELS[i] for i in IRS])
        ax.set_xlabel("IR (pos:neg)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(title="Top-3 features")
    fig.suptitle(f"{dataset_name} - {METHOD_NAMES[method]}")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_stability(stab, co, method, dataset_name, path):
    import matplotlib.pyplot as plt
    ind = INDICATORS[method][0]
    s = stab[stab.indicator == ind].iloc[0]
    c = co[(co.indicator == ind) & (co.features == "all")].iloc[0]
    x = np.arange(len(IRS))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, [s[f"IR {IR_LABELS[i]}"] for i in IRS], marker="o", color="#1f77b4", label=ind)
    ax.set_ylabel(ind, color="#1f77b4")
    ax.set_xticks(x, [IR_LABELS[i] for i in IRS])
    ax.set_xlabel("IR (pos:neg)")
    ax2 = ax.twinx()
    ax2.plot(x, [c[f"shapvar IR {IR_LABELS[i]}"] for i in IRS], marker="s", color="#ff7f0e")
    ax2.set_ylabel("SHAP dispersion", color="#ff7f0e")
    ax.set_title(f"{dataset_name} - {METHOD_NAMES[method]}: rho = {c.rho_shapvar_vs_indicator:+.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(ab, method, dataset_name, path, ax=None):
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4))
    g = ab[(ab.model == method) & (ab.features == "top3")].set_index("IR").reindex([IR_LABELS[k] for k in IRS])
    x = np.arange(len(IRS))
    for k, (col, color, lab) in enumerate((("model_effect", "#1f77b4", "model"),
                                           ("background_effect", "#ff7f0e", "background"),
                                           ("interaction", "#7f7f7f", "interaction"))):
        ax.bar(x + (k - 1) * 0.27, g[col], 0.27, color=color, label=lab,
               yerr=[np.maximum(0, g[col] - g[f"{col}_lo"]), np.maximum(0, g[f"{col}_hi"] - g[col])], capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [IR_LABELS[k] for k in IRS])
    ax.set_xlabel("IR (pos:neg)")
    ax.set_title(METHOD_NAMES[method])
    ax.set_ylabel("Effect on the SHAP dispersion")
    if own:
        ax.legend()
        fig.suptitle(dataset_name)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_ablation_1x4(ab, dataset_name, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for k, (ax, m) in enumerate(zip(axes, METHODS)):
        plot_ablation(ab, m, dataset_name, None, ax=ax)
        if k:
            ax.set_ylabel("")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{dataset_name} factorial ablation (top-3 features)")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_kernelshap(rows, method, dataset_name, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (col, lab) in zip(axes, (("r_per_row", "Pearson r per instance"), ("rho_ranking", "Spearman rho of rankings"))):
        data = [rows[rows.IR == IR_LABELS[i]][col].dropna().to_numpy() for i in IRS]
        ax.boxplot(data, labels=[IR_LABELS[i] for i in IRS])
        ax.set_xlabel("IR (pos:neg)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{dataset_name} - {METHOD_NAMES[method]}: KernelSHAP vs native explainer")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
