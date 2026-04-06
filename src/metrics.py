import numpy as np

def gini(y):
    """Calculates Gini Impurity for a classification array."""
    if len(y) == 0: return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(p**2)

def entropy(y):
    """Calculates Entropy for a classification array."""
    if len(y) == 0: return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))
