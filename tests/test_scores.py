"""
Tests for src/scores.py: hand-computed values + brute-force reference implementations.

Run from the project root:
  python -m pytest tests/ -v
"""
import numpy as np
import pytest

from src.scores import KNN, Mahalanobis, energy, max_logit, msp


def test_logit_scores_by_hand():
    logits = np.array([[0.0, 0.0], [np.log(3.0), 0.0]])
    assert msp(logits) == pytest.approx([0.5, 0.75])               # e^a / (e^a + e^b)
    assert max_logit(logits) == pytest.approx([0.0, np.log(3.0)])
    assert energy(logits) == pytest.approx([np.log(2.0), np.log(4.0)])


def test_logit_scores_stable_for_huge_logits():
    logits = np.array([[1000.0, 0.0, -1000.0]])
    assert msp(logits)[0] == pytest.approx(1.0)
    assert energy(logits)[0] == pytest.approx(1000.0)


def test_mahalanobis_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 8)) @ rng.normal(size=(8, 8))       # correlated features
    y = rng.integers(0, 3, 600)
    X += y[:, None] * 2.0
    m = Mahalanobis(X, y, 3)
    q = rng.normal(size=(20, 8))
    mu = np.stack([X[y == c].mean(0) for c in range(3)])
    Xc = X - mu[y]
    P = np.linalg.inv(Xc.T @ Xc / len(X))
    ref = np.array([[(f - mu[c]) @ P @ (f - mu[c]) for c in range(3)] for f in q])
    assert m.distances(q) == pytest.approx(ref, rel=1e-8, abs=1e-8)
    assert m.score(q) == pytest.approx(-ref.min(1), rel=1e-8, abs=1e-8)


def test_knn_matches_brute_force():
    rng = np.random.default_rng(1)
    bank, q = rng.normal(size=(500, 16)), rng.normal(size=(30, 16))
    nb = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    nq = q / np.linalg.norm(q, axis=1, keepdims=True)
    d = np.linalg.norm(nq[:, None, :] - nb[None, :, :], axis=2)
    ref = -np.sort(d, axis=1)[:, 9]                                 # 10th nearest
    got = KNN(bank, k=10, device="cpu").score(q, chunk=7)           # odd chunk: tests chunking
    assert got == pytest.approx(ref, abs=1e-5)


def test_known_is_higher():
    """A point at a class mean must look more 'known' than a far-away point."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 4))
    y = np.zeros(300, int)
    near, far = X.mean(0, keepdims=True), X.mean(0, keepdims=True) + 50
    m = Mahalanobis(X, y, 1)
    assert m.score(near)[0] > m.score(far)[0]
    bank = np.array([1.0, 0, 0, 0]) + 0.1 * rng.normal(size=(300, 4))   # all pointing along +x
    k = KNN(bank, k=5, device="cpu")
    toward, away = np.array([[1.0, 0, 0, 0]]), np.array([[-1.0, 0, 0, 0]])
    assert k.score(toward)[0] > k.score(away)[0]