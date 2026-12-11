"""The measures used by scripts/qg_cluster_eval.py (issue #8), on small made-up clusterings."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("matplotlib")
pytest.importorskip("pandas")

from qg_cluster_eval import (  # noqa: E402 (after the importorskip lines)
    greedy_match_share,
    group_gaps,
    held_out_information,
    one_jet_clusters,
    particle_groups,  # noqa: E402
    variance_explained,
)


def test_matched_share_ignores_cluster_numbers():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert greedy_match_share(a, np.array([2, 2, 0, 0, 1, 1]), 3) == 1.0
    assert greedy_match_share(a, np.array([2, 2, 0, 0, 1, 0]), 3) == pytest.approx(5 / 6)


def test_matched_share_pairs_each_cluster_once():
    # everything in one cluster on one side can only keep the largest overlap
    assert greedy_match_share(np.array([0, 1, 2, 2]), np.zeros(4, dtype=int), 3) == 0.5


def test_held_out_information_is_one_bit_for_pure_groups_and_zero_for_useless_ones():
    g = np.repeat([0, 1], 5000)
    assert held_out_information(g, g, g, g, 2) == pytest.approx(1.0, abs=1e-3)
    y = np.tile([0, 1], 5000)
    assert held_out_information(g, y, g, y, 2) == pytest.approx(0.0, abs=1e-3)


def test_held_out_information_handles_a_group_unseen_in_training():
    v = held_out_information(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([2, 2]), np.array([0, 1]), 3)
    assert v == pytest.approx(0.0)


def test_variance_explained():
    g = np.array([0, 0, 1, 1])
    assert variance_explained(g, np.array([3, 3, 9, 9]), 3) == pytest.approx(1.0)
    assert variance_explained(g, np.array([3, 9, 3, 9]), 3) == pytest.approx(0.0)
    assert variance_explained(g, np.array([5, 5, 5, 5]), 2) == 0.0


def test_particle_groups_cover_every_jet_once():
    n = np.arange(1, 101)
    y = n % 2
    g = particle_groups(n, n, y)
    parts = [m for name, m in g.items() if name.endswith("particles") or name.endswith("+ particles")]
    assert len(parts) == 4 and (np.sum(parts, axis=0) == 1).all()
    assert (g["quark"] ^ g["gluon"]).all() and g["all jets"].all()


def test_group_gaps_are_relative_to_the_reference():
    d_ref = np.array([1.0, 1.0, 2.0, 2.0])
    d = np.array([1.1, 1.1, 1.0, 1.0])
    g = group_gaps(d, d_ref, {"a": np.array([True, True, False, False]), "b": np.array([False, False, True, True])})
    assert g["a"] == pytest.approx(0.1) and g["b"] == pytest.approx(-0.5)


def test_one_jet_clusters_follows_the_jet_not_the_cluster_number():
    first = np.array([0, 1, 1, 2, 3])
    last = np.array([3, 1, 1, 1, 0])
    # cluster i started on row start[i]: cluster 3 started on row 0 (its own lone jet), cluster 0 did not start on row 4
    r = one_jet_clusters(first, last, np.array([2, 1, 3, 0]), 4)
    assert (r["alone_after_first"], r["alone_after_last"], r["alone_both_times"]) == (3, 2, 2)
    assert r["alone_after_last_on_own_start"] == 1 and list(r["rows"]) == [0, 4]
