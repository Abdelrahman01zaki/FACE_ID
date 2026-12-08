"""Day 3: Gaussian Naive Bayes (from scratch) + entropy / information-gain helpers.

Naive Bayes (Lecture 7):  posterior ~ prior * likelihood   (evidence is the same for all classes)
    log P(c | x) = log P(c) + sum_j log N(x_j ; mean_cj, var_cj)  + const
The "naive" part: features are assumed conditionally independent given the class.

Entropy / Information Gain (Lecture 6):
    H(S)  = - sum_c p_c * log2(p_c)
    IG(S, A) = H(S) - sum_v (|S_v| / |S|) * H(S_v)
"""
import numpy as np


class GaussianNB:
    def __init__(self, var_smoothing=1e-9):
        # var_smoothing plays the role of Laplace smoothing for continuous features:
        # it prevents zero variance (the "zero-frequency" problem of Lecture 7).
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]
        self.theta_ = np.zeros((n_classes, n_features))   # per-class means
        self.var_ = np.zeros((n_classes, n_features))     # per-class variances
        self.priors_ = np.zeros(n_classes)
        eps = self.var_smoothing * X.var(axis=0).max()
        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.theta_[i] = Xc.mean(axis=0)
            self.var_[i] = Xc.var(axis=0) + eps
            self.priors_[i] = len(Xc) / len(X)
        return self

    def joint_log_likelihood(self, X):
        """Unnormalised log posterior, shape (n_samples, n_classes)."""
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((len(X), len(self.classes_)))
        for i in range(len(self.classes_)):
            log_prior = np.log(self.priors_[i])
            log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i]))
            log_exp = -0.5 * np.sum((X - self.theta_[i]) ** 2 / self.var_[i], axis=1)
            out[:, i] = log_prior + log_norm + log_exp
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)           # numerical stability
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)         # divide by the evidence

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


def entropy(labels):
    """Shannon entropy (base 2) of a label array."""
    labels = np.asarray(labels)
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def information_gain(feature_values, labels):
    """IG of a categorical feature with respect to the labels."""
    feature_values = np.asarray(feature_values)
    labels = np.asarray(labels)
    total = entropy(labels)
    weighted = 0.0
    for v in np.unique(feature_values):
        mask = feature_values == v
        weighted += mask.mean() * entropy(labels[mask])
    return total - weighted