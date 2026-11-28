"""
Evaluation metrics for full-spectrum open-set recognition.

Convention used everywhere: a HIGHER score means "more likely KNOWN".
(Scores where higher = more unknown, e.g. energy, must be negated before calling these.)

Functions
  accuracy, macro_f1, per_class_accuracy   -> "is the class right?"   (known images only)
  auroc, threshold_at_tpr, rates_at,
  fpr_at_tpr                               -> "can it tell known from unknown?"
  oscr                                     -> both at once
  group_resample_indices, group_bootstrap  -> confidence intervals that respect split groups
"""
import numpy as np


# ---------------------------------------------------------------- closed-set
def accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def macro_f1(y_true, y_pred):
    """Mean F1 over the classes PRESENT in y_true. A wrong prediction into a class that
    is absent from y_true still counts as a miss for the true class."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def per_class_accuracy(y_true, y_pred, min_n=30):
    """{class: (accuracy, n)} for classes with at least min_n samples."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for c in np.unique(y_true):
        m = y_true == c
        if m.sum() >= min_n:
            out[c] = (float((y_pred[m] == c).mean()), int(m.sum()))
    return out


# ---------------------------------------------------------------- known vs unknown
def _avg_ranks(x):
    """Ranks 1..n; tied values get the average of their ranks."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.r_[0, np.flatnonzero(xs[1:] != xs[:-1]) + 1]
    ends = np.r_[starts[1:], len(x)]
    ranks = np.empty(len(x))
    ranks[order] = np.repeat((starts + ends + 1) / 2, ends - starts)
    return ranks


def auroc(s_known, s_unknown):
    """P(score of a random known > score of a random unknown), ties count 1/2.
    Computed exactly with the Mann-Whitney rank formula (no curve approximation)."""
    s_known = np.asarray(s_known, dtype=np.float64)
    s_unknown = np.asarray(s_unknown, dtype=np.float64)
    n1, n0 = len(s_known), len(s_unknown)
    r = _avg_ranks(np.concatenate([s_known, s_unknown]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def threshold_at_tpr(s_known, tpr=0.95):
    """Threshold t such that 'score >= t' accepts at least `tpr` of the known samples:
    t = the ceil(tpr * n)-th largest known score."""
    s = np.sort(np.asarray(s_known, dtype=np.float64))[::-1]
    k = int(np.ceil(tpr * len(s)))
    return float(s[k - 1])


def rates_at(t, s_known, s_unknown):
    """(TPR, FPR) when every sample with score >= t is accepted as known."""
    return (float((np.asarray(s_known) >= t).mean()),
            float((np.asarray(s_unknown) >= t).mean()))


def fpr_at_tpr(s_known, s_unknown, tpr=0.95):
    """Fraction of unknowns wrongly accepted when 95% of knowns are accepted."""
    return rates_at(threshold_at_tpr(s_known, tpr), s_known, s_unknown)[1]


def oscr(s_known, correct, s_unknown):
    """Open-Set Classification Rate (Dhamija et al., 2018): area under the curve of
      CCR(t) = fraction of known samples with score >= t AND correctly classified
      FPR(t) = fraction of unknown samples with score >= t
    swept over all thresholds. Equals AUROC if every known is classified correctly;
    equals closed-set accuracy if known and unknown are perfectly separated."""
    s = np.concatenate([np.asarray(s_known, dtype=np.float64),
                        np.asarray(s_unknown, dtype=np.float64)])
    corr = np.r_[np.asarray(correct, dtype=bool), np.zeros(len(s_unknown), dtype=bool)]
    unk = np.r_[np.zeros(len(s_known), dtype=bool), np.ones(len(s_unknown), dtype=bool)]
    order = np.argsort(-s, kind="mergesort")
    s, corr, unk = s[order], corr[order], unk[order]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]   # end of each tie block
    ccr = np.r_[0.0, np.cumsum(corr)[last] / len(s_known)]
    fpr = np.r_[0.0, np.cumsum(unk)[last] / len(s_unknown)]
    return float(np.trapezoid(ccr, fpr))


# ---------------------------------------------------------------- confidence intervals
def group_resample_indices(groups, rng):
    """One bootstrap resample that keeps groups whole: draw groups with replacement,
    then every sample appears as many times as its group was drawn."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inv.max() + 1
    times_drawn = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
    return np.repeat(np.arange(len(inv)), times_drawn[inv])


def group_bootstrap(fn, groups, n_boot=1000, seed=0, alpha=0.05):
    """(point, low, high): fn(indices) -> float is evaluated on the full data and on
    n_boot group resamples; the interval is the percentile interval."""
    rng = np.random.default_rng(seed)
    point = fn(np.arange(len(groups)))
    stats = np.array([fn(group_resample_indices(groups, rng)) for _ in range(n_boot)])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)