import numpy as np
import pandas as pd

JACCARD_DEPTH = 3


def _sk_tree_arrays(est):
    t = est.tree_
    return t.children_left, t.children_right, t.feature, t.threshold


def _node_depths(left, right):
    depth = np.zeros(len(left), dtype=np.int32)
    stack = [0]
    while stack:
        n = stack.pop()
        for c in (left[n], right[n]):
            if c != -1:
                depth[c] = depth[n] + 1
                stack.append(c)
    return depth


def _xgb_tree_arrays(booster, feature_names):
    df = booster.trees_to_dataframe()
    fidx = {f: i for i, f in enumerate(feature_names)}
    trees = []
    for _, dt in df.groupby("Tree", sort=True):
        n_nodes = int(dt["Node"].max()) + 1
        left = np.full(n_nodes, -1, dtype=np.int64)
        right = np.full(n_nodes, -1, dtype=np.int64)
        feat = np.full(n_nodes, -2, dtype=np.int64)
        thr = np.zeros(n_nodes)
        inner = dt[dt["Feature"] != "Leaf"]
        nid = inner["Node"].to_numpy(int)
        left[nid] = [int(s.split("-")[1]) for s in inner["Yes"]]
        right[nid] = [int(s.split("-")[1]) for s in inner["No"]]
        feat[nid] = [fidx[f] for f in inner["Feature"]]
        thr[nid] = inner["Split"].to_numpy(float)
        trees.append((left, right, feat, thr))
    return trees


def _trees(model_key, model, feature_names):
    if model_key == "rf":
        return [_sk_tree_arrays(e) for e in model.estimators_], "le"
    return _xgb_tree_arrays(model.get_booster(), feature_names), "lt"


def _leaf_depth_and_paths(tree, X, rule, top):
    left, right, feat, thr = tree
    n = X.shape[0]
    node = np.zeros(n, dtype=np.int64)
    depth = np.zeros(n, dtype=np.int32)
    used = np.zeros((n, X.shape[1]), dtype=bool)
    active = left[node] != -1
    level = 0
    while active.any():
        rows = np.flatnonzero(active)
        nd = node[rows]
        f = feat[nd]
        if level < top:
            used[rows, f] = True
        x = X[rows, f]
        go_left = (x.astype(np.float64) <= thr[nd]) if rule == "le" else (x < thr[nd].astype(np.float32))
        node[rows] = np.where(go_left, left[nd], right[nd])
        depth[rows] += 1
        level += 1
        active = left[node] != -1
    return depth, used


def tree_stability(model_key, model, X_min: pd.DataFrame):
    if len(X_min) == 0:
        return np.nan, np.nan
    X = X_min.to_numpy(dtype=np.float32)
    trees, rule = _trees(model_key, model, list(X_min.columns))
    depths, paths = [], []
    for tr in trees:
        d, u = _leaf_depth_and_paths(tr, X, rule, JACCARD_DEPTH)
        depths.append(d.mean())
        paths.append(u)
    pcs = float(np.mean(depths))

    P = np.stack(paths, axis=1).astype(np.float32)
    T = P.shape[1]
    iu = np.triu_indices(T, k=1)
    jac = []
    for A in P:
        inter = A @ A.T
        size = A.sum(1)
        union = size[:, None] + size[None, :] - inter
        j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        jac.append(j[iu].mean())
    return pcs, float(np.mean(jac))


def param_vector(model_key, model_obj, feature_names):
    if model_key == "poly":
        clf = model_obj["clf"]
        s = pd.Series(clf.coef_.ravel(), index=model_obj["poly_names"])
        s["(intercept)"] = float(clf.intercept_[0])
        return s
    if model_key == "mlp":
        names, vals = [], []
        for layer in model_obj.layers:
            for w, wv in zip(layer.weights, layer.get_weights()):
                kind = w.name.split("/")[-1].split(":")[0]
                if wv.ndim == 2 and layer is model_obj.layers[1]:
                    for i, f in enumerate(feature_names):
                        names += [f"{layer.name}.{kind}[{f}][{j}]" for j in range(wv.shape[1])]
                        vals.append(wv[i])
                else:
                    names += [f"{layer.name}.{kind}[{k}]" for k in range(wv.size)]
                    vals.append(wv.ravel())
        return pd.Series(np.concatenate(vals), index=names)
    raise ValueError(model_key)


def vmp_by_ir(vectors):
    if len(vectors) < 2:
        return np.nan, {s: np.nan for s, _ in vectors}
    M = pd.concat({s: v for s, v in vectors}, axis=1).fillna(0.0)
    var = M.var(axis=1, ddof=1)
    dev2 = M.sub(M.mean(axis=1), axis=0).pow(2).mean(axis=0)
    return float(var.mean()), dev2.to_dict()
