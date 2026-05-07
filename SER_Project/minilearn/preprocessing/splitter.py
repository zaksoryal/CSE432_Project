import numpy as np


def train_test_split(*arrays, test_size=0.2, random_state=None, stratify=None):
    """Split arrays into train/test subsets. Matches sklearn's signature."""
    if not arrays:
        raise ValueError("At least one array is required.")

    n_samples = len(arrays[0])
    for arr in arrays[1:]:
        if len(arr) != n_samples:
            raise ValueError("All arrays must have the same number of samples.")

    arrays = [np.array(arr) for arr in arrays]
    rng = np.random.default_rng(random_state)

    if stratify is not None:
        # preserves class proportions across the split
        labels = np.array(stratify)
        train_idx, test_idx = [], []
        for cls in np.unique(labels):
            cls_idx = rng.permutation(np.where(labels == cls)[0])
            n_test = max(1, int(np.ceil(len(cls_idx) * test_size)))
            test_idx.append(cls_idx[:n_test])
            train_idx.append(cls_idx[n_test:])
        train_idx = rng.permutation(np.concatenate(train_idx))
        test_idx = rng.permutation(np.concatenate(test_idx))
    else:
        indices = rng.permutation(n_samples)
        n_test = int(np.ceil(n_samples * test_size))
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]

    return [part for arr in arrays for part in (arr[train_idx], arr[test_idx])]
