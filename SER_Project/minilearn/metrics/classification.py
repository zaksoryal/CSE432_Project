import copy

import numpy as np


def _resolve_labels(y_true, y_pred):
    return np.sort(np.unique(np.concatenate([y_true, y_pred])))


def accuracy_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred, labels=None):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if labels is None:
        labels = _resolve_labels(y_true, y_pred)
    labels = np.array(labels)
    n = len(labels)
    t_idx = np.searchsorted(labels, y_true)
    p_idx = np.searchsorted(labels, y_pred)
    t_safe = np.clip(t_idx, 0, n - 1)
    p_safe = np.clip(p_idx, 0, n - 1)
    valid = (labels[t_safe] == y_true) & (labels[p_safe] == y_pred)
    flat = np.ravel_multi_index((t_safe[valid], p_safe[valid]), (n, n))
    cm = np.bincount(flat, minlength=n * n).reshape(n, n)
    return cm, labels


def _per_class_precision_recall_f1(y_true, y_pred, labels):
    cm, _ = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    support = cm.sum(axis=1)
    precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    recall = np.where(support > 0, tp / support, 0.0)
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1, support


def _aggregate(values, support, average):
    if average == "per_class":
        return values
    if average == "weighted":
        return np.average(values, weights=support)
    return values.mean()


def precision_score(y_true, y_pred, average="macro", labels=None):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    if labels is None:
        labels = _resolve_labels(y_true, y_pred)
    prec, _, _, support = _per_class_precision_recall_f1(y_true, y_pred, labels)
    return _aggregate(prec, support, average)


def recall_score(y_true, y_pred, average="macro", labels=None):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    if labels is None:
        labels = _resolve_labels(y_true, y_pred)
    _, rec, _, support = _per_class_precision_recall_f1(y_true, y_pred, labels)
    return _aggregate(rec, support, average)


def f1_score(y_true, y_pred, average="macro", labels=None):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    if labels is None:
        labels = _resolve_labels(y_true, y_pred)
    _, _, f1, support = _per_class_precision_recall_f1(y_true, y_pred, labels)
    return _aggregate(f1, support, average)


def classification_report(y_true, y_pred, target_names=None):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    labels = _resolve_labels(y_true, y_pred)
    prec, rec, f1, support = _per_class_precision_recall_f1(y_true, y_pred, labels)

    if target_names is None:
        target_names = [str(lbl) for lbl in labels]

    header = f"{'':>15s}  {'precision':>9s}  {'recall':>9s}  {'f1-score':>9s}  {'support':>9s}\n\n"
    rows = ""
    for i, name in enumerate(target_names):
        rows += f"{name:>15s}  {prec[i]:>9.4f}  {rec[i]:>9.4f}  {f1[i]:>9.4f}  {support[i]:>9d}\n"

    n_total = support.sum()
    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f = prec.mean(), rec.mean(), f1.mean()
    weighted_p = np.average(prec, weights=support)
    weighted_r = np.average(rec, weights=support)
    weighted_f = np.average(f1, weights=support)

    rows += f"\n{'accuracy':>15s}  {'':>9s}  {'':>9s}  {acc:>9.4f}  {n_total:>9d}\n"
    rows += f"{'macro avg':>15s}  {macro_p:>9.4f}  {macro_r:>9.4f}  {macro_f:>9.4f}  {n_total:>9d}\n"
    rows += f"{'weighted avg':>15s}  {weighted_p:>9.4f}  {weighted_r:>9.4f}  {weighted_f:>9.4f}  {n_total:>9d}\n"

    return header + rows


def k_fold_cv(model, X, y, k=5, random_state=None, stratify=True):
    X = np.array(X, dtype=float)
    y = np.array(y)
    rng = np.random.default_rng(random_state)

    if stratify:
        fold_indices = [[] for _ in range(k)]
        for cls in np.unique(y):
            cls_idx = rng.permutation(np.where(y == cls)[0])
            for fold_i, chunk in enumerate(np.array_split(cls_idx, k)):
                fold_indices[fold_i].extend(chunk.tolist())
        fold_indices = [np.array(fi) for fi in fold_indices]
    else:
        fold_indices = list(np.array_split(rng.permutation(len(y)), k))

    scores = {"accuracy": [], "precision": [], "recall": [], "f1": []}

    for fold_i in range(k):
        test_idx = fold_indices[fold_i]
        train_idx = np.concatenate([fold_indices[j] for j in range(k) if j != fold_i])
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        m = copy.deepcopy(model)
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_te)

        scores["accuracy"].append(accuracy_score(y_te, y_pred))
        scores["precision"].append(precision_score(y_te, y_pred, average="macro"))
        scores["recall"].append(recall_score(y_te, y_pred, average="macro"))
        scores["f1"].append(f1_score(y_te, y_pred, average="macro"))

    return scores
