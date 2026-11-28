"""
Tests for src/metrics.py: hand-computed answers + cross-checks against scikit-learn.

Run from the project root:
  python -m pytest tests/ -v
"""
import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from src.metrics import (accuracy, auroc, fpr_at_tpr, group_bootstrap, group_resample_indices,
                         macro_f1, oscr, per_class_accuracy, rates_at, threshold_at_tpr)


# --- closed-set ---
def test_accuracy_and_macro_f1_by_hand():
    y_true, y_pred = [0, 0, 1, 1], [0, 1, 1, 1]
    assert accuracy(y_true, y_pred) == 0.75
    # class 0: tp=1 fp=0 fn=1 -> 2/3 ; class 1: tp=2 fp=1 fn=0 -> 4/5 ; mean = 0.7333
    assert macro_f1(y_true, y_pred) == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_macro_f1_matches_sklearn_with_absent_predicted_class():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, 500)          # classes 0-4 present
    y_pred = rng.integers(0, 7, 500)          # model can also predict 5, 6 (absent classes)
    ref = f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro")
    assert macro_f1(y_true, y_pred) == pytest.approx(ref)


def test_per_class_accuracy_min_n():
    y_true = np.r_[np.zeros(40), np.ones(5)]
    y_pred = np.r_[np.zeros(30), np.ones(10), np.ones(5)]
    out = per_class_accuracy(y_true, y_pred, min_n=30)
    assert list(out) == [0.0] and out[0.0] == (0.75, 40)


# --- known vs unknown ---
def test_auroc_by_hand():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1, 2], [3, 4]) == 0.0
    assert auroc([5, 5], [5, 5]) == 0.5
    # pairs: 0.9>0.7, 0.9>0.2, 0.6<0.7, 0.6>0.2 -> 3/4
    assert auroc([0.9, 0.6], [0.7, 0.2]) == 0.75


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    sk = np.round(rng.normal(1, 1, 3000), 1)   # rounding creates many ties
    su = np.round(rng.normal(0, 1, 2000), 1)
    ref = roc_auc_score(np.r_[np.ones(3000), np.zeros(2000)], np.r_[sk, su])
    assert auroc(sk, su) == pytest.approx(ref, abs=1e-12)


def test_fpr_at_95_by_hand():
    sk = np.arange(1, 101)                     # 100 knowns; 95th largest = 6
    assert threshold_at_tpr(sk, 0.95) == 6
    assert rates_at(6, sk, [5.5, 6, 7, 50]) == (0.95, 0.75)
    assert fpr_at_tpr(sk, [5.5, 6, 7, 50]) == 0.75


# --- OSCR ---
def test_oscr_by_hand():
    # thresholds 0.9,0.7,0.6,0.4,0.2 -> (FPR,CCR): (0,1/3) (.5,1/3) (.5,2/3) (.5,2/3) (1,2/3)
    # area = 0.5*(1/3) + 0.5*(2/3) = 0.5
    assert oscr([0.9, 0.6, 0.4], [True, True, False], [0.7, 0.2]) == pytest.approx(0.5)


def test_oscr_tie_is_diagonal():
    assert oscr([0.5], [True], [0.5]) == pytest.approx(0.5)


def test_oscr_equals_auroc_when_all_correct():
    rng = np.random.default_rng(2)
    sk, su = np.round(rng.normal(1, 1, 1000), 1), np.round(rng.normal(0, 1, 800), 1)
    assert oscr(sk, np.ones(1000, bool), su) == pytest.approx(auroc(sk, su), abs=1e-12)


def test_oscr_equals_accuracy_when_perfectly_separated():
    rng = np.random.default_rng(3)
    correct = rng.random(1000) < 0.6
    assert oscr(rng.random(1000) + 2, correct, rng.random(500)) == pytest.approx(correct.mean())


# --- group bootstrap ---
def test_resample_keeps_groups_whole():
    groups = np.r_[np.zeros(3), np.ones(2), np.arange(2, 50)]   # one group of 3, one of 2, 48 singletons
    rng = np.random.default_rng(4)
    for _ in range(200):
        counts = np.bincount(group_resample_indices(groups, rng), minlength=len(groups))
        assert len(set(counts[:3])) == 1 and len(set(counts[3:5])) == 1


def test_bootstrap_ci_width_matches_theory():
    rng = np.random.default_rng(5)
    x = (rng.random(2000) < 0.7).astype(float)
    point, lo, hi = group_bootstrap(lambda idx: x[idx].mean(), np.arange(2000), n_boot=1000)
    theory = 2 * 1.96 * np.sqrt(point * (1 - point) / 2000)    # ~0.040
    assert lo < point < hi
    assert hi - lo == pytest.approx(theory, rel=0.15)


def test_bootstrap_constant_metric():
    assert group_bootstrap(lambda idx: 1.0, np.arange(10), n_boot=50) == (1.0, 1.0, 1.0)