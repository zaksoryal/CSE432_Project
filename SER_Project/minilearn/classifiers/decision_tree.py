# CART decision tree classifier (Classification and Regression Trees)
#
# splitting criterion: Gini impurity (default) or entropy
# stopping conditions: max_depth, min_samples_split, min_samples_leaf
# multi-class: natively supported — leaf stores the majority class
#
# why CART instead of ID3/C4.5?
#   CART uses binary splits (one threshold per feature) and works with
#   continuous features directly, which suits our MFCC-based feature vectors.

import numpy as np


class _Node:
    __slots__ = (
        'feature', 'threshold', 'left', 'right', 'value', 'n_samples', 'impurity'
    )

    def __init__(self):
        self.feature   = None   # feature index (None for leaf)
        self.threshold = None   # split threshold (None for leaf)
        self.left      = None   # left child  (x <= threshold)
        self.right     = None   # right child (x >  threshold)
        self.value     = None   # majority class label (set only for leaves)
        self.n_samples = 0
        self.impurity  = 0.0


class DecisionTree:
    def __init__(
        self,
        criterion='gini',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=None,
    ):
        """
        Parameters
        ----------
        criterion        : 'gini' or 'entropy'
        max_depth        : maximum tree depth (None = grow until pure / min_samples)
        min_samples_split: minimum samples required to attempt a split
        min_samples_leaf : minimum samples required in each child after a split
        max_features     : number of features to consider at each split
                           (int, float fraction, 'sqrt', 'log2', or None = all)
        random_state     : seed for feature sub-sampling reproducibility
        """
        self.criterion         = criterion
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf  = min_samples_leaf
        self.max_features      = max_features
        self.random_state      = random_state

        self.root_       = None
        self.n_features_ = None
        self.classes_    = None
        self.n_classes_  = None
        self.feature_importances_ = None

    # ------------------------------------------------------------------
    # impurity measures
    # ------------------------------------------------------------------
    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes_)
        probs  = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def _entropy(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes_)
        probs  = counts[counts > 0] / len(y)
        return -np.sum(probs * np.log2(probs))

    def _impurity(self, y):
        return self._gini(y) if self.criterion == 'gini' else self._entropy(y)

    # ------------------------------------------------------------------
    # split search
    # ------------------------------------------------------------------
    def _n_features_to_try(self, n_total):
        mf = self.max_features
        if mf is None:
            return n_total
        if isinstance(mf, int):
            return min(mf, n_total)
        if isinstance(mf, float):
            return max(1, int(mf * n_total))
        if mf == 'sqrt':
            return max(1, int(np.sqrt(n_total)))
        if mf == 'log2':
            return max(1, int(np.log2(n_total)))
        return n_total

    def _best_split(self, X, y, rng):
        n_samples, n_total = X.shape
        n_try = self._n_features_to_try(n_total)

        if n_try < n_total:
            feat_indices = rng.choice(n_total, size=n_try, replace=False)
        else:
            feat_indices = np.arange(n_total)

        best_gain      = -np.inf
        best_feature   = None
        best_threshold = None
        parent_imp     = self._impurity(y)

        for feat in feat_indices:
            values = X[:, feat]
            # candidate thresholds: midpoints between sorted unique values
            uniq = np.unique(values)
            if len(uniq) < 2:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0

            for thr in thresholds:
                left_mask  = values <= thr
                right_mask = ~left_mask

                n_left  = left_mask.sum()
                n_right = right_mask.sum()

                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                y_left  = y[left_mask]
                y_right = y[right_mask]

                weighted_imp = (
                    n_left  * self._impurity(y_left) +
                    n_right * self._impurity(y_right)
                ) / n_samples

                gain = parent_imp - weighted_imp

                if gain > best_gain:
                    best_gain      = gain
                    best_feature   = feat
                    best_threshold = thr

        return best_feature, best_threshold, best_gain

    # ------------------------------------------------------------------
    # tree building
    # ------------------------------------------------------------------
    def _leaf_value(self, y):
        counts = np.bincount(y, minlength=self.n_classes_)
        return self.classes_[np.argmax(counts)]

    def _build(self, X, y, depth, rng):
        node = _Node()
        node.n_samples = len(y)
        node.impurity  = self._impurity(y)

        # leaf conditions
        if (
            (self.max_depth is not None and depth >= self.max_depth) or
            len(y) < self.min_samples_split or
            node.impurity == 0.0
        ):
            node.value = self._leaf_value(y)
            return node

        feat, thr, gain = self._best_split(X, y, rng)

        if feat is None or gain <= 0:
            node.value = self._leaf_value(y)
            return node

        # track feature importances as impurity-weighted usage
        self.feature_importances_[feat] += gain * node.n_samples

        node.feature   = feat
        node.threshold = thr

        left_mask  = X[:, feat] <= thr
        right_mask = ~left_mask

        node.left  = self._build(X[left_mask],  y[left_mask],  depth + 1, rng)
        node.right = self._build(X[right_mask], y[right_mask], depth + 1, rng)

        return node

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.classes_    = np.sort(np.unique(y))
        self.n_classes_  = len(self.classes_)
        self.n_features_ = X.shape[1]

        # encode labels as 0..n_classes-1 for bincount
        label_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_enc = np.array([label_to_idx[c] for c in y], dtype=int)

        self.feature_importances_ = np.zeros(self.n_features_)
        rng = np.random.default_rng(self.random_state)

        self.root_ = self._build(X, y_enc, depth=0, rng=rng)

        # normalise importances
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total

        return self

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        X = np.array(X, dtype=float)
        if self.root_ is None:
            raise RuntimeError("Call fit() before predict().")
        # _predict_one already returns actual class labels (set by _leaf_value)
        return np.array([self._predict_one(x, self.root_) for x in X])

    def score(self, X, y):
        from minilearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))

    def get_depth(self):
        def _depth(node):
            if node is None or node.value is not None:
                return 0
            return 1 + max(_depth(node.left), _depth(node.right))
        return _depth(self.root_)

    def get_n_leaves(self):
        def _count(node):
            if node is None:
                return 0
            if node.value is not None:
                return 1
            return _count(node.left) + _count(node.right)
        return _count(self.root_)
