"""
minilearn.metrics
=================
Evaluation metrics for regression, classification, and clustering,
implemented from scratch using only NumPy.
"""

from .regression import mean_squared_error, root_mean_squared_error, mean_absolute_error, r2_score
from .classification import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    k_fold_cv,
)
from .clustering import adjusted_rand_score, normalized_mutual_info_score, purity_score

__all__ = [
    # Regression
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    # Classification
    "accuracy_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "confusion_matrix",
    "classification_report",
    "k_fold_cv",
    # Clustering
    "adjusted_rand_score",
    "normalized_mutual_info_score",
    "purity_score",
]
