"""
test_information_theory.py -- Checks for the information-theory identities used
in Chapter 16 (probability and information theory for language models).

Run:
    python -m pytest code/test_information_theory.py -q
"""

import importlib.util
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "information_theory", Path(__file__).resolve().parent / "10_information_theory.py")
it = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(it)

rng = np.random.default_rng(0)


def random_dist(k):
    return rng.dirichlet(np.ones(k))


# --- Gibbs' inequality: KL(p || q) >= 0, with equality iff p == q -----------
def test_kl_is_nonnegative():
    for k in (2, 5, 50):
        for _ in range(200):
            p, q = random_dist(k), random_dist(k)
            assert it.kl_divergence(p, q) >= 0.0


def test_kl_zero_only_at_equality():
    p = random_dist(7)
    assert it.kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    q = p.copy()
    q[0] += 0.01
    q[1] -= 0.01
    assert it.kl_divergence(p, q) > 1e-6


def test_kl_is_not_symmetric():
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.4, 0.2])
    assert it.kl_divergence(p, q) != pytest.approx(it.kl_divergence(q, p), abs=1e-6)


# --- CE(p, q) = H(p) + KL(p || q) ------------------------------------------
def test_cross_entropy_identity():
    for k in (3, 10, 100):
        for _ in range(100):
            p, q = random_dist(k), random_dist(k)
            ce = it.cross_entropy(p, q)
            assert ce == pytest.approx(it.entropy(p) + it.kl_divergence(p, q), abs=1e-10)
            assert ce >= it.entropy(p) - 1e-12          # loss can never go below H(data)


def test_cross_entropy_with_itself_is_entropy():
    p = random_dist(9)
    assert it.cross_entropy(p, p) == pytest.approx(it.entropy(p), abs=1e-12)


# --- nats <-> bits -----------------------------------------------------------
def test_nats_bits_conversion():
    assert it.nats_to_bits(math.log(2)) == pytest.approx(1.0)
    assert it.bits_to_nats(1.0) == pytest.approx(math.log(2))
    x = 2.37
    assert it.bits_to_nats(it.nats_to_bits(x)) == pytest.approx(x)
    p = random_dist(6)
    assert it.entropy(p, base=2) == pytest.approx(it.nats_to_bits(it.entropy(p)))
    # uniform over V: ln V nats = log2 V bits
    u = np.full(37, 1 / 37)
    assert it.entropy(u) == pytest.approx(math.log(37))
    assert it.entropy(u, base=2) == pytest.approx(math.log2(37))


# --- entropy sanity ----------------------------------------------------------
def test_entropy_extremes():
    assert it.entropy([0.5, 0.5], base=2) == pytest.approx(1.0)
    assert it.entropy([1.0, 0.0]) == pytest.approx(0.0)      # 0 log 0 = 0
    for _ in range(50):
        p = random_dist(12)
        assert 0.0 <= it.entropy(p) <= math.log(12) + 1e-12   # uniform is the max


# --- MLE unigram = counts / total; it minimises the corpus cross-entropy ------
def test_mle_unigram_equals_relative_frequency():
    corpus = "the cat sat on the mat the cat ate the rat".split()
    p = it.unigram_mle(corpus)
    c = Counter(corpus)
    assert sum(p.values()) == pytest.approx(1.0)
    for w, k in c.items():
        assert p[w] == pytest.approx(k / len(corpus))
    assert p["the"] == pytest.approx(4 / 11)


def test_mle_minimises_cross_entropy():
    corpus = "a a a b b c".split()
    p = it.unigram_mle(corpus)
    ce_mle = -it.corpus_log_likelihood(corpus, p) / len(corpus)
    emp = np.array([p[w] for w in sorted(p)])
    assert ce_mle == pytest.approx(it.entropy(emp))             # CE at the MLE == H(empirical)
    words = sorted(p)
    for _ in range(200):                                        # every other q does worse
        q = dict(zip(words, random_dist(len(words))))
        assert -it.corpus_log_likelihood(corpus, q) / len(corpus) >= ce_mle - 1e-12


# --- softmax as a categorical distribution; logits = log p + const -----------
def test_logits_are_log_probs_up_to_a_constant():
    z = rng.normal(size=20)
    lp = it.log_softmax(z)
    assert np.exp(lp).sum() == pytest.approx(1.0)
    assert np.allclose(z - lp, (z - lp)[0])                    # same constant everywhere
    assert np.allclose(it.softmax(z + 3.7), it.softmax(z))     # shift invariance


def test_log_softmax_survives_a_large_common_offset():
    # 1e17 + log(3) == 1e17 in float64 (the spacing there is 16), so the normaliser must be subtracted
    # in shifted coordinates; subtracting (max + log-sum) from z would return three zeros.
    assert 1e17 + math.log(3) == 1e17
    for offset in (1e17, -1e17):
        lp = it.log_softmax([offset] * 3)
        assert np.allclose(lp, -math.log(3))
        assert np.exp(lp).sum() == pytest.approx(1.0)
    lp = it.log_softmax([1e17, 1e17 + 16, 1e17 + 32])           # representable neighbours, 16 apart
    assert np.allclose(lp, it.log_softmax([0.0, 16.0, 32.0]))
    assert np.exp(lp).sum() == pytest.approx(1.0)


# --- temperature -> entropy is monotonic, with the right limits --------------
def test_temperature_entropy_monotonic():
    for k in (3, 50):
        z = rng.normal(size=k) * 2
        temps = np.logspace(-1.5, 1.5, 60)
        H = [it.entropy(it.softmax(z, T), base=2) for T in temps]
        assert all(b >= a - 1e-9 for a, b in zip(H, H[1:]))     # non-decreasing in T
        assert it.entropy(it.softmax(z, 1e-3), base=2) == pytest.approx(0.0, abs=1e-6)
        assert it.entropy(it.softmax(z, 1e4), base=2) == pytest.approx(math.log2(k), abs=1e-3)


# --- calibration: ECE is 0 for a perfectly calibrated predictor --------------
def test_ece_zero_when_calibrated_and_positive_when_not():
    conf = np.full(4000, 0.7)
    correct = np.zeros(4000)
    correct[:2800] = 1                                          # 70% correct at confidence 0.7
    ece, _ = it.expected_calibration_error(conf, correct)
    assert ece == pytest.approx(0.0, abs=1e-12)
    ece2, _ = it.expected_calibration_error(conf, np.zeros(4000))   # 0% correct at 0.7
    assert ece2 == pytest.approx(0.7)


# --- arithmetic coding: interval width == P(string) --------------------------
def test_arithmetic_coding_interval_equals_probability():
    probs = {"a": 0.5, "b": 0.25, "c": 0.25}
    low, high = it.arithmetic_code("abca", probs, ["a", "b", "c"])
    assert float(high - low) == pytest.approx(0.5 * 0.25 * 0.25 * 0.5)
    assert 0 <= low < high <= 1
