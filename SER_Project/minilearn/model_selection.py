# model selection utilities: grid search cross-validation
#
# grid_search_cv exhaustively evaluates every parameter combination in param_grid
# using stratified k-fold CV, scoring on accuracy.  Returns ranked results and the
# best parameter dict so the caller can retrain a final model.

import itertools
import numpy as np
from .metrics.classification import k_fold_cv


def grid_search_cv(model_class, param_grid, X, y, k=5, random_state=None, fixed_params=None):
    """
    Exhaustive grid search using k-fold CV.

    Parameters
    ----------
    model_class : class
        Model class with fit(X, y) / predict(X) interface.
    param_grid : dict
        {param_name: [value1, value2, ...]}
    fixed_params : dict, optional
        Parameters always passed to the constructor (not varied).

    Returns
    -------
    results : list of dicts
        Each entry has keys: params, mean_accuracy, std_accuracy,
        mean_f1, std_f1, mean_precision, std_precision,
        mean_recall, std_recall, fold_accuracy.
        Sorted best-first by mean_accuracy.
    best_params : dict
    best_score : float
    """
    if fixed_params is None:
        fixed_params = {}

    keys = list(param_grid.keys())
    values = list(param_grid.values())

    results = []
    best_score = -np.inf
    best_params = None

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        all_params = {**fixed_params, **params}
        model = model_class(**all_params)
        cv = k_fold_cv(model, X, y, k=k, random_state=random_state, stratify=True)

        mean_acc = float(np.mean(cv['accuracy']))
        results.append({
            'params':            params,
            'mean_accuracy':     mean_acc,
            'std_accuracy':      float(np.std(cv['accuracy'])),
            'mean_f1':           float(np.mean(cv['f1'])),
            'std_f1':            float(np.std(cv['f1'])),
            'mean_precision':    float(np.mean(cv['precision'])),
            'std_precision':     float(np.std(cv['precision'])),
            'mean_recall':       float(np.mean(cv['recall'])),
            'std_recall':        float(np.std(cv['recall'])),
            'fold_accuracy':     cv['accuracy'],
        })

        if mean_acc > best_score:
            best_score = mean_acc
            best_params = params

    results.sort(key=lambda r: r['mean_accuracy'], reverse=True)
    return results, best_params, best_score
