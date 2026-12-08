"""Clustering metrics computed from scratch (labels are used ONLY for evaluation)."""
import numpy as np


def contingency(y_true, y_pred):
    _, t = np.unique(y_true, return_inverse=True)
    _, p = np.unique(y_pred, return_inverse=True)
    M = np.zeros((t.max() + 1, p.max() + 1), dtype=np.int64)
    np.add.at(M, (t, p), 1)
    return M


def purity(y_true, y_pred):
    """Each cluster votes for its majority true class; purity = fraction of points that agree."""
    M = contingency(y_true, y_pred)
    return float(M.max(axis=0).sum() / M.sum())


def adjusted_rand_index(y_true, y_pred):
    """ARI: 1 = identical partitions, about 0 = random labelling (can be slightly negative)."""
    M = contingency(y_true, y_pred)
    comb2 = lambda x: x * (x - 1) / 2.0
    n = M.sum()
    sum_ij = comb2(M).sum()
    sum_a = comb2(M.sum(axis=1)).sum()
    sum_b = comb2(M.sum(axis=0)).sum()
    expected = sum_a * sum_b / comb2(n)
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))