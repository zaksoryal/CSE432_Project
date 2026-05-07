import itertools

import numpy as np

from .metrics.classification import k_fold_cv


def _ms(arr):
    return float(np.mean(arr)), float(np.std(arr))


def grid_search_cv(model_class, param_grid, X, y, k=5, random_state=None, fixed_params=None):
    """Exhaustive grid search with stratified k-fold CV, scored on accuracy.
    Returns (results_sorted_by_accuracy, best_params, best_score)."""
    if fixed_params is None:
        fixed_params = {}

    keys = param_grid.keys()
    results = []

    for combo in itertools.product(*param_grid.values()):
        params = dict(zip(keys, combo))
        cv = k_fold_cv(model_class(**{**fixed_params, **params}), X, y,
                       k=k, random_state=random_state, stratify=True)
        acc = cv['accuracy']
        m_acc, s_acc = _ms(acc)
        m_f1,  s_f1  = _ms(cv['f1'])
        m_p,   s_p   = _ms(cv['precision'])
        m_r,   s_r   = _ms(cv['recall'])
        results.append({
            'params':         params,
            'mean_accuracy':  m_acc,
            'std_accuracy':   s_acc,
            'mean_f1':        m_f1,
            'std_f1':         s_f1,
            'mean_precision': m_p,
            'std_precision':  s_p,
            'mean_recall':    m_r,
            'std_recall':     s_r,
            'fold_accuracy':  acc,
        })

    results.sort(key=lambda r: r['mean_accuracy'], reverse=True)
    return results, results[0]['params'], results[0]['mean_accuracy']
