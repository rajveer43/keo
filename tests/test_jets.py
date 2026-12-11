"""Quark-Gluon jet vectors (issue #8) on small made-up jets."""

import h5py
import numpy as np
import pytest

from keo.config import parse_dataset_config
from keo.data.jets import (
    SUMMARY_FEATURES,
    VARIANTS,
    JetError,
    Variant,
    build,
    centre,
    constituent_vectors,
    summary_vectors,
)
from keo.data.prep import prepare


def _jets(n=40, m=12, seed=0):
    """Unsorted jets with a random direction, 1..m particles each, zero-padded at the end."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, m, 4))
    for i in range(n):
        c = int(rng.integers(1, m + 1))
        X[i, :c, 0] = rng.gamma(0.7, 20.0, c) + 0.01
        X[i, :c, 1] = rng.uniform(-1.7, 1.7) + rng.normal(0, 0.1, c)
        X[i, :c, 2] = rng.uniform(0, 2 * np.pi) + rng.normal(0, 0.1, c)
        X[i, :c, 3] = rng.choice([211, -211, 22], c)
    return X


def test_particles_are_sorted_by_pt_before_truncation():
    X = np.zeros((1, 4, 4))
    X[0, :, 0] = [1.0, 30.0, 2.0, 20.0]
    X[0, :, 1] = [0.1, 0.2, 0.3, 0.4]
    v = constituent_vectors(X, 2).reshape(2, 3)
    np.testing.assert_allclose(v[:, 0], np.log1p([30.0, 20.0]), rtol=1e-6)
    yc = (X[0, :, 0] * X[0, :, 1]).sum() / 53.0  # the centre uses all particles, also the two that are cut off
    np.testing.assert_allclose(v[:, 1], [0.2 - yc, 0.4 - yc], rtol=1e-6)


def test_ties_keep_the_source_order():
    X = np.zeros((1, 3, 4))
    X[0, :, 0] = [5.0, 5.0, 5.0]
    X[0, :, 1] = [0.3, -0.1, 0.1]
    v = constituent_vectors(X, 3).reshape(3, 3)
    np.testing.assert_allclose(v[:, 1], [0.2, -0.2, 0.0], atol=1e-6)


def test_phi_wrap_around_edge():
    X = np.zeros((1, 2, 4))
    X[0, :, 0] = [10.0, 10.0]
    X[0, :, 2] = [0.1, 2 * np.pi - 0.1]  # 0.2 apart across the edge, not 6.08
    _, _, dphi = centre(X)
    np.testing.assert_allclose(dphi[0], [0.1, -0.1], atol=1e-12)


def test_rotating_a_jet_in_phi_or_shifting_in_rapidity_changes_nothing():
    X = _jets()
    Y = X.copy()
    real = X[..., 0] > 0
    Y[..., 2] = np.where(real, np.mod(X[..., 2] + 2.5, 2 * np.pi), 0.0)
    Y[..., 1] = np.where(real, X[..., 1] + 0.7, 0.0)
    for f in (lambda a: constituent_vectors(a, 8), lambda a: constituent_vectors(a, 8, physical=True), summary_vectors):
        np.testing.assert_allclose(f(X), f(Y), rtol=1e-4, atol=1e-5)


def test_particle_order_and_pdgid_do_not_matter():
    X = _jets()
    rng = np.random.default_rng(1)
    Y = X.copy()
    for i in range(len(Y)):
        c = int((Y[i, :, 0] > 0).sum())
        Y[i, :c] = Y[i, rng.permutation(c)]
    Y[..., 3] = 0.0
    np.testing.assert_allclose(constituent_vectors(X, 6), constituent_vectors(Y, 6), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(summary_vectors(X), summary_vectors(Y), rtol=1e-6, atol=1e-6)


def test_one_particle_jet_and_empty_slots():
    X = np.zeros((1, 3, 4))
    X[0, 0] = [100.0, 1.2, 4.0, 22]
    v = constituent_vectors(X, 5)  # more slots than the file has particles
    assert v.shape == (1, 15)
    np.testing.assert_allclose(v[0, 0], np.log1p(100.0), rtol=1e-6)
    np.testing.assert_allclose(v[0, 1:], 0.0, atol=1e-12)
    s = dict(zip(SUMMARY_FEATURES, summary_vectors(X)[0]))
    assert s["n_particles"] == 1 and s["sum_pt"] == 100 and s["ptd"] == 1 and s["z_max"] == 1
    assert s["mass"] == pytest.approx(0.0, abs=1e-4) and s["width"] == pytest.approx(0.0, abs=1e-8)


def test_summary_values_on_a_two_particle_jet():
    X = np.zeros((1, 2, 4))
    X[0, :, 0] = [30.0, 10.0]
    X[0, :, 2] = [0.0, 0.4]  # same rapidity, 0.4 apart in phi
    s = dict(zip(SUMMARY_FEATURES, summary_vectors(X)[0]))
    phic = np.arctan2(10 * np.sin(0.4), 30 + 10 * np.cos(0.4))
    dr = np.array([phic, 0.4 - phic])
    z = np.array([0.75, 0.25])
    assert s["mass"] == pytest.approx(np.sqrt(2 * 30 * 10 * (1 - np.cos(0.4))), rel=1e-5)  # two massless particles
    assert s["width"] == pytest.approx(float((z * dr).sum()), rel=1e-5)
    assert s["les_houches_angularity"] == pytest.approx(float((z * np.sqrt(dr / 0.4)).sum()), rel=1e-5)
    assert s["ptd"] == pytest.approx(np.sqrt(1000) / 40, rel=1e-6)


def test_physical_scaling():
    X = np.zeros((1, 2, 4))
    X[0, :, 0] = [30.0, 10.0]
    X[0, :, 1] = [0.0, 0.4]
    v = constituent_vectors(X, 1, physical=True)[0]  # share uses all particles even when only one is kept
    np.testing.assert_allclose(v, [0.75, -0.25, 0.0], atol=1e-6)


def test_bad_input_is_refused():
    with pytest.raises(JetError):
        summary_vectors(np.zeros((1, 3, 4)))  # a jet with no particle
    X = _jets(2)
    X[0, 0, 0] = -1.0
    with pytest.raises(JetError):
        constituent_vectors(X, 4)
    with pytest.raises(JetError):
        constituent_vectors(_jets(2), 0)


def test_variant_dimensions():
    assert {n: v.d for n, v in VARIANTS.items()} == {
        "qgjets150": 150,
        "qgfeat7": 7,
        "qgjets96": 96,
        "qgjets300": 300,
        "qgjets150phys": 150,
    }


def _write(tmp_path, n_files=3, n=40):
    files, X_all, y_all = [], [], []
    for i in range(n_files):
        X = _jets(n, m=10 + i, seed=i)  # files differ in padded width, as the real ones do
        y = (np.random.default_rng(100 + i).random(n) < 0.5).astype(np.float64)
        p = tmp_path / f"f{i}.npz"
        np.savez(p, X=X, y=y)
        files.append(p)
        X_all.append(constituent_vectors(X, 6))
        y_all.append(y)
    return files, np.vstack(X_all), np.concatenate(y_all)


def test_build_keeps_labels_aligned_and_is_reproducible(tmp_path):
    files, V, y = _write(tmp_path)
    var = Variant("constituents", 6)
    rep = build(files, tmp_path / "a" / "j.hdf5", var, test_n=30, seed=0)
    build(files, tmp_path / "b" / "j.hdf5", var, test_n=30, seed=0)
    assert (tmp_path / "a" / "j.hdf5").read_bytes() == (tmp_path / "b" / "j.hdf5").read_bytes()
    assert rep["n_train"] == 90 and rep["n_test"] == 30 and rep["d"] == 18
    by_row = {V[i].tobytes(): (y[i], int((V[i].reshape(6, 3)[:, 0] > 0).sum())) for i in range(len(V))}
    with h5py.File(tmp_path / "a" / "j.hdf5", "r") as f:
        for side in ("train", "test"):
            rows, lab, nc = f[side][:], f[f"{side}_label"][:], f[f"{side}_nconst"][:]
            for r, a, c in zip(rows, lab, nc):
                assert by_row[r.tobytes()][0] == a
                assert min(int(c), 6) == by_row[r.tobytes()][1]


def test_every_variant_holds_out_the_same_jets(tmp_path):
    files, _, _ = _write(tmp_path)
    build(files, tmp_path / "c.hdf5", Variant("constituents", 4), test_n=25, seed=0)
    build(files, tmp_path / "s.hdf5", Variant("summary"), test_n=25, seed=0)
    with h5py.File(tmp_path / "c.hdf5", "r") as a, h5py.File(tmp_path / "s.hdf5", "r") as b:
        np.testing.assert_array_equal(a["test_nconst"][:], b["test_nconst"][:])
        np.testing.assert_array_equal(a["test_label"][:], b["test_label"][:])


def test_side_arrays_follow_their_rows_through_prepare(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    train = rng.standard_normal((50, 3)).astype(np.float32)
    ev = rng.standard_normal((20, 3)).astype(np.float32)
    ev[4] = train[7]  # removed by the eval-vs-train dedup, so later rows move up
    (tmp_path / "toy").mkdir()
    with h5py.File(tmp_path / "toy" / "toy.hdf5", "w") as f:
        f["train"], f["test"] = train, ev
        f["train_label"], f["test_label"] = np.arange(50), 1000 + np.arange(20)
    monkeypatch.setattr("keo.data.download.data_dir", lambda: tmp_path)
    cfg = parse_dataset_config(
        {
            "name": "toy",
            "d": 3,
            "n_train": 50,
            "n_eval": 20,
            "normalize": False,
            "standardize": True,
            "source": {
                "type": "local",
                "filename": "toy.hdf5",
                "format": "hdf5",
                "train_key": "train",
                "eval_key": "test",
                "side_arrays": ["label"],
            },
        }
    )
    p = prepare(cfg)
    assert p.report["dedup"]["eval_removed_present_in_train"] == 1
    np.testing.assert_array_equal(p.train_side["label"], np.arange(50))
    np.testing.assert_array_equal(p.val_side["label"], 1000 + p.val_rows)
    np.testing.assert_array_equal(p.test_side["label"], 1000 + p.test_rows)
    assert 1004 not in set(p.val_side["label"]) | set(p.test_side["label"])
    assert p.report["side_arrays"]["label"]["train"]["n"] == 50


def test_jet_dataset_configs_match_the_variants():
    from keo.config import load_dataset_config

    for name, var in VARIANTS.items():
        cfg = load_dataset_config(name)
        assert cfg.d == var.d and cfg.source.side_arrays == ("label", "nconst")
        assert cfg.n_train == 1_900_000 and cfg.n_eval == 100_000
        assert cfg.standardize == (name != "qgjets150phys") and not cfg.normalize
        assert len(cfg.source.sha256) == 64
