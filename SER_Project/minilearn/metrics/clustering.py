# clustering evaluation metrics implemented from scratch using only NumPy
#
# ARI (Adjusted Rand Index): ranges [-1, 1]; 1 = perfect, 0 = random
# NMI (Normalised Mutual Information): ranges [0, 1]; 1 = perfect
# purity_score: fraction of points whose cluster majority matches the true label

import numpy as np


def _contingency_table(labels_true, labels_pred):
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    n_classes = len(classes)
    n_clusters = len(clusters)
    class_idx = {c: i for i, c in enumerate(classes)}
    cluster_idx = {c: i for i, c in enumerate(clusters)}

    table = np.zeros((n_classes, n_clusters), dtype=np.int64)
    for t, p in zip(labels_true, labels_pred):
        table[class_idx[t], cluster_idx[p]] += 1
    return table


def adjusted_rand_score(labels_true, labels_pred):
    """Adjusted Rand Index — chance-corrected similarity between two clusterings."""
    labels_true = np.array(labels_true)
    labels_pred = np.array(labels_pred)
    n = len(labels_true)

    table = _contingency_table(labels_true, labels_pred)

    def comb2(x):
        return x * (x - 1) / 2.0

    # sum of C(n_ij, 2) over all cells
    sum_comb_cells = comb2(table).sum()

    a = table.sum(axis=1)   # row sums (true class totals)
    b = table.sum(axis=0)   # col sums (cluster totals)

    sum_comb_a = comb2(a).sum()
    sum_comb_b = comb2(b).sum()
    comb_n = comb2(n)

    expected = sum_comb_a * sum_comb_b / comb_n if comb_n > 0 else 0.0
    max_val = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_val - expected
    if denom == 0:
        return 1.0 if sum_comb_cells == expected else 0.0
    return (sum_comb_cells - expected) / denom


def normalized_mutual_info_score(labels_true, labels_pred):
    """Normalised Mutual Information — geometric mean normalisation."""
    labels_true = np.array(labels_true)
    labels_pred = np.array(labels_pred)
    n = len(labels_true)

    table = _contingency_table(labels_true, labels_pred)

    a = table.sum(axis=1)  # (n_classes,)
    b = table.sum(axis=0)  # (n_clusters,)

    # mutual information
    mi = 0.0
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            if table[i, j] > 0:
                mi += table[i, j] / n * np.log(
                    (n * table[i, j]) / (a[i] * b[j])
                )

    # entropies
    def entropy(counts):
        p = counts[counts > 0] / n
        return -np.sum(p * np.log(p))

    h_true = entropy(a)
    h_pred = entropy(b)

    denom = np.sqrt(h_true * h_pred)
    return mi / denom if denom > 0 else 0.0


def purity_score(labels_true, labels_pred):
    """Cluster purity: fraction of samples that match the majority label in their cluster."""
    labels_true = np.array(labels_true)
    labels_pred = np.array(labels_pred)
    table = _contingency_table(labels_true, labels_pred)
    return table.max(axis=0).sum() / len(labels_true)
