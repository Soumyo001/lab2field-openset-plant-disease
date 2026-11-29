"""
Post-hoc "is this known?" scores. Convention (same as src/metrics.py): HIGHER = more likely KNOWN.

From logits (the 38 raw class scores):
  msp        max softmax probability                      (Hendrycks & Gimpel, 2017)
  max_logit  largest raw logit                            (Hendrycks et al., 2022)
  energy     logsumexp of logits = -(free energy), T = 1  (Liu et al., 2020)
From pre-logit features (fitted on pv_train only):
  Mahalanobis  -(min over classes of the Mahalanobis distance to the class mean,
                 one covariance shared by all classes)    (Lee et al., 2018)
  KNN          -(distance to the k-th nearest pv_train feature, after L2 normalisation),
                 k = 50                                   (Sun et al., 2022)
"""
import numpy as np
import torch


def _logsumexp(logits):
    m = logits.max(1, keepdims=True)
    return (m + np.log(np.exp(logits - m).sum(1, keepdims=True)))[:, 0]


def msp(logits):
    logits = np.asarray(logits, dtype=np.float64)
    return np.exp(logits.max(1) - _logsumexp(logits))


def max_logit(logits):
    return np.asarray(logits, dtype=np.float64).max(1)


def energy(logits):
    return _logsumexp(np.asarray(logits, dtype=np.float64))


class Mahalanobis:
    """Class means + one shared covariance, estimated from training features.
    d_c(f) = (f - mu_c)^T P (f - mu_c), P = pseudo-inverse of the covariance.
    Expanded as f^T P f - 2 f^T P mu_c + mu_c^T P mu_c so all 38 distances cost one matmul."""

    def __init__(self, feats, y, n_classes):
        X = np.asarray(feats, dtype=np.float64)
        y = np.asarray(y)
        self.mu = np.stack([X[y == c].mean(0) for c in range(n_classes)])
        Xc = X - self.mu[y]
        cov = Xc.T @ Xc / len(X)
        self.P = np.linalg.pinv(cov, hermitian=True)
        self.muPmu = np.einsum("cd,de,ce->c", self.mu, self.P, self.mu)

    def distances(self, feats):
        X = np.asarray(feats, dtype=np.float64)
        A = X @ self.P
        return (A * X).sum(1)[:, None] - 2 * A @ self.mu.T + self.muPmu[None, :]

    def score(self, feats):
        return -self.distances(feats).min(1)


def _l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class KNN:
    """Distance to the k-th nearest training feature on the unit sphere."""

    def __init__(self, feats, k=50, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bank = torch.from_numpy(_l2norm(feats)).to(self.device)
        self.k = k

    @torch.no_grad()
    def score(self, feats, chunk=1024):
        q = torch.from_numpy(_l2norm(feats)).to(self.device)
        out = []
        for i in range(0, len(q), chunk):
            sim = q[i:i + chunk] @ self.bank.T                    # cosine similarity
            kth = sim.topk(self.k, dim=1).values[:, -1]           # k-th largest similarity
            out.append(-torch.sqrt(torch.clamp(2 - 2 * kth, min=0)))   # -(Euclidean distance)
        return torch.cat(out).cpu().numpy().astype(np.float64)