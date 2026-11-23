import math

import numpy as np

from hallu.baselines import (discrete_semantic_entropy, kle, nli_baseline_scores, selfcheck_nli,
                             semantic_entropy, semantic_ids)
from hallu.probe import p_true_from_logprobs, parse_confidence

E, N, C = [0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0]  # entail, neutral, contradiction


def tensor(groups):
    """pair[i, j]: entailment inside a group, contradiction across groups."""
    m = len(groups)
    t = np.zeros((m, m, 3))
    for i in range(m):
        for j in range(m):
            t[i, j] = E if groups[i] == groups[j] else C
    return t


def test_semantic_ids_recovers_groups():
    ids = semantic_ids(tensor([0, 0, 1, 1, 1]))
    assert list(ids) == [0, 0, 1, 1, 1]


def test_non_strict_merges_one_way_entail_plus_neutral_but_strict_does_not():
    t = tensor([0, 1])
    t[0, 1], t[1, 0] = E, N
    assert semantic_ids(t).max() == 0
    assert semantic_ids(t, strict=True).max() == 1


def test_discrete_se_values():
    assert discrete_semantic_entropy(np.zeros(10, dtype=int)) == 0.0
    assert math.isclose(discrete_semantic_entropy(np.array([0] * 5 + [1] * 5)), math.log(2))


def test_se_uses_likelihoods():
    ids = np.array([0, 1])
    even = semantic_entropy(ids, [-1.0, -1.0])
    skewed = semantic_entropy(ids, [-0.1, -5.0])
    assert math.isclose(even, math.log(2)) and skewed < even


def test_kle_increases_with_disagreement():
    agree = kle(tensor([0] * 10))
    split = kle(tensor([0] * 5 + [1] * 5))
    scatter = kle(tensor(list(range(10))))
    assert agree < split < scatter


def test_selfcheck():
    assert selfcheck_nli(np.array([E] * 4)) == 0.0
    assert selfcheck_nli(np.array([C] * 4)) == 1.0


def test_all_scores_keys_and_order():
    lo = nli_baseline_scores(tensor([0] * 10), np.array([E] * 10), logliks=[-1.0] * 10)
    hi = nli_baseline_scores(tensor(list(range(10))), np.array([C] * 10), logliks=[-1.0] * 10)
    for k in ("se", "se_discrete", "kle", "selfcheck_nli", "lin_eigv_nli", "lin_degree_nli"):
        assert hi[k] > lo[k], k


def test_probe_parsers():
    assert math.isclose(p_true_from_logprobs({"A": math.log(0.6), " B": math.log(0.2), "C": -1}), 0.75)
    assert p_true_from_logprobs({"x": -1.0}) is None
    assert parse_confidence("85") == 0.85 and parse_confidence("Confidence: 40%") == 0.40
    assert parse_confidence("none") is None
