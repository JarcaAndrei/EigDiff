import os
import gc
import json
import numpy as np
import torch
from sklearn.decomposition import PCA

def top_k_sampling(
    combined_score,
    var,
    var_ratio,
    budget,
    variance_weighted,
):
    logs = []
    used = set()

    n_samples = combined_score.shape[1]
    n_pcs = var

    def allocate(n_total, var_slice):
        v = np.asarray(var_slice)
        if not variance_weighted:
            v = np.ones_like(v)
        v = v / (v.sum() + 1e-8)
        k = np.floor(v * n_total).astype(int)
        diff = n_total - k.sum()
        if diff > 0:
            for i in np.argsort(-v)[:diff]:
                k[i] += 1
        return k

    var_ratio = np.asarray(var_ratio[:n_pcs])
    k_pcs = allocate(budget, var_ratio)

    for pc in range(n_pcs):
        k_pc = int(k_pcs[pc])
        if k_pc <= 0:
            continue

        scores_full = combined_score[pc]
        idx = np.fromiter((i for i in range(n_samples) if i not in used),
                          dtype=np.int64)
        if len(idx) == 0:
            continue

        local_scores = scores_full[idx]
        top_k = min(k_pc, len(idx))
        order = np.argpartition(-local_scores, top_k - 1)[:top_k]
        order = order[np.argsort(-local_scores[order])]

        for j in order:
            i = int(idx[j])
            used.add(i)
            logs.append({"index": i, "pc": int(pc),
                         "score": float(scores_full[i])})

    return logs


def get_strategy_indexes(
    dataset_name,
    fixed_seed,
    threshold,
    budget,
    variance_weighted,
    n_components=1000,
    base_path="all_embeddings",
    strategy="eigdiff",
    indices_path="baseline_indices",
):
    path = os.path.join(base_path, f"embeddings_{dataset_name}_{fixed_seed}.npz")
    data = np.load(path)
    X = data["X"]
    print("X shape (N=pairs, D):", X.shape)

    if strategy != "eigdiff":
        # selected beforehand on the chosen images by dataset_creation/select_baselines.py
        sel_path = os.path.join(indices_path, f"{strategy}_{dataset_name}_{fixed_seed}.json")
        with open(sel_path) as f:
            sel = json.load(f)
        k = budget
        if (sel["n"], sel["k"]) != (X.shape[0], k):
            raise ValueError(f"{sel_path} was selected with n={sel['n']}, k={sel['k']}; this run has n={X.shape[0]}, k={k}")
        return sel["indices"]

    n_components = min(n_components, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components, random_state=fixed_seed)
    pca.fit(X)
    var_ratio = pca.explained_variance_ratio_
    eigenvectors = pca.components_

    cumvar = np.cumsum(var_ratio)

    def pcs_for(t):
        reached = np.argmax(cumvar >= t)
        return (int(reached) + 1) if cumvar[reached] >= t else len(cumvar)

    var = pcs_for(threshold)

    Y = data["Y"]
    combined_score = (eigenvectors @ X.T - eigenvectors @ Y.T).astype(np.float32)

    del pca, eigenvectors, X, data
    del Y
    gc.collect()
    torch.cuda.empty_cache()

    logs = top_k_sampling(
        combined_score=combined_score,
        var=var,
        var_ratio=var_ratio,
        budget=budget,
        variance_weighted=variance_weighted,
    )

    print("total unique: ", len(set(l["index"] for l in logs)))

    return [x["index"] for x in logs]