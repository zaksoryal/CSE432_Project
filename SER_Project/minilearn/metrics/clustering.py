import numpy as np


def _comb2(x):
    return x * (x - 1) / 2.0


def _entropy(counts, n):
    p = counts[counts > 0] / n
    return -np.sum(p * np.log(p))


def _contingency_table(labels_true, labels_pred):
    labels_true = np.array(labels_true)
    labels_pred = np.array(labels_pred)
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    n_classes, n_clusters = len(classes), len(clusters)
    t_idx = np.searchsorted(classes, labels_true)
    p_idx = np.searchsorted(clusters, labels_pred)
    flat = np.ravel_multi_index((t_idx, p_idx), (n_classes, n_clusters))
    return np.bincount(flat, minlength=n_classes * n_clusters).reshape(n_classes, n_clusters)


def adjusted_rand_score(labels_true, labels_pred):
    """Adjusted Rand Index — chance-corrected similarity between two clusterings."""
    table = _contingency_table(labels_true, labels_pred)
    n = table.sum()

    sum_comb_cells = _comb2(table).sum()
    a = table.sum(axis=1)
    b = table.sum(axis=0)
    sum_comb_a = _comb2(a).sum()
    sum_comb_b = _comb2(b).sum()
    comb_n = _comb2(n)

    expected = sum_comb_a * sum_comb_b / comb_n if comb_n > 0 else 0.0
    max_val = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_val - expected
    if denom == 0:
        return 1.0 if sum_comb_cells == expected else 0.0
    return (sum_comb_cells - expected) / denom


def normalized_mutual_info_score(labels_true, labels_pred):
    """Normalised Mutual Information — geometric mean normalisation."""
    table = _contingency_table(labels_true, labels_pred)
    n = table.sum()

    a = table.sum(axis=1)
    b = table.sum(axis=0)

    mask = table > 0
    mi = np.sum((table[mask] / n) * np.log((n * table[mask]) / np.outer(a, b)[mask]))

    denom = np.sqrt(_entropy(a, n) * _entropy(b, n))
    return mi / denom if denom > 0 else 0.0


def purity_score(labels_true, labels_pred):
    """Cluster purity: fraction of samples that match the majority label in their cluster."""
    table = _contingency_table(labels_true, labels_pred)
    return table.max(axis=0).sum() / table.sum()
