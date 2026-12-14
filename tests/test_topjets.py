"""Top Quark Tagging jet vectors (issue #7) on small made-up files in the source layout."""

import h5py
import numpy as np
import pytest

from keo.data.jets import SUMMARY_FEATURES, JetError, constituent_vectors, summary_vectors
from keo.data.topjets import SLOTS, VARIANTS, Variant, build, check_layout, to_pt_eta_phi, vectorise

try:  # the real files are blosc compressed; the made-up ones are not, but the module imports the plugin
    import hdf5plugin  # noqa: F401

    HAVE_PLUGIN = True
except ImportError:  # pragma: no cover
    HAVE_PLUGIN = False


def _four_vectors(pt, eta, phi):
    pt, eta, phi = map(np.asarray, (pt, eta, phi))
    return np.stack([pt * np.cosh(eta), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], axis=-1)


def _jets(n=30, seed=0, max_particles=12):
    """(n, 200, 4) of (E, PX, PY, PZ): massless, pT sorted, real particles first, the rest zero."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, SLOTS, 4))
    for i in range(n):
        c = int(rng.integers(2, max_particles + 1))
        pt = np.sort(rng.gamma(0.8, 40.0, c) + 0.5)[::-1]
        eta = rng.uniform(-1.5, 1.5) + rng.normal(0, 0.2, c)
        phi = rng.uniform(-np.pi, np.pi) + rng.normal(0, 0.2, c)
        X[i, :c] = _four_vectors(pt, eta, phi)
    return X


def _fake_file(path, X, label, ttv=0, n_truth=4):
    """A table in the layout of the source: index, 804 floats, two integers; names stored as the source stores them."""
    names = [f"{c}_{i}" for i in range(SLOTS) for c in ("E", "PX", "PY", "PZ")] + [
        "truthE",
        "truthPX",
        "truthPY",
        "truthPZ",
    ]
    n = X.shape[0]
    dt = np.dtype([("index", "<i8"), ("values_block_0", "<f4", (len(names),)), ("values_block_1", "<i8", (2,))])
    arr = np.zeros(n, dtype=dt)
    arr["values_block_0"][:, : 4 * SLOTS] = X.reshape(n, -1)
    arr["values_block_1"][:, 0] = ttv
    arr["values_block_1"][:, 1] = label

    def kind(ns):
        return b"(lp1\n" + b"".join(b"S'%s'\np%d\na" % (s.encode(), i + 2) for i, s in enumerate(ns)) + b"."

    with h5py.File(path, "w") as f:
        t = f.create_group("table").create_dataset("table", data=arr)
        t.attrs["values_block_0_kind"] = np.bytes_(kind(names))
        t.attrs["values_block_1_kind"] = np.bytes_(kind(["ttv", "is_signal_new"]))


def test_four_vectors_become_pt_eta_phi():
    X = _four_vectors([[20.0, 5.0]], [[0.7, -1.1]], [[0.3, -2.9]])
    P = to_pt_eta_phi(X)
    np.testing.assert_allclose(P[0, :, 0], [20.0, 5.0], rtol=1e-12)
    np.testing.assert_allclose(P[0, :, 1], [0.7, -1.1], rtol=1e-12)
    np.testing.assert_allclose(P[0, :, 2], [0.3, -2.9], rtol=1e-12)


def test_empty_slots_stay_exactly_zero():
    X = _jets(5)
    P = to_pt_eta_phi(X)
    empty = X[..., 0] == 0
    assert (P[empty] == 0.0).all()
    assert ((P[..., 0] > 0) == ~empty).all()


def test_a_real_particle_without_pt_is_refused():
    X = np.zeros((1, 3, 4))
    X[0, 0] = [50.0, 0.0, 0.0, 50.0]  # along the beam: E > 0 but pT = 0
    with pytest.raises(JetError):
        to_pt_eta_phi(X)
    X[0, 0] = [np.nan, 1.0, 1.0, 1.0]
    with pytest.raises(JetError):
        to_pt_eta_phi(X)


def test_raw_vector_is_the_published_columns_as_they_are():
    X = _jets(6)
    raw = X.reshape(6, -1).astype(np.float32)
    v = vectorise(raw, VARIANTS["topraw800"])
    assert v.shape == (6, 800) and v.dtype == np.float32
    np.testing.assert_array_equal(v, raw)


def test_constituent_vector_matches_the_quark_gluon_recipe_and_ignores_direction():
    X = _jets(10)
    raw = X.reshape(10, -1).astype(np.float32)
    var = Variant("constituents", 5)
    v = vectorise(raw, var)
    assert v.shape == (10, 15)
    np.testing.assert_allclose(v, constituent_vectors(to_pt_eta_phi(raw.reshape(10, SLOTS, 4)), 5), rtol=1e-6)
    # rotate every jet about the beam axis and shift it in eta: nothing changes
    P = to_pt_eta_phi(raw.reshape(10, SLOTS, 4))
    real = P[..., 0] > 0
    Q = _four_vectors(P[..., 0], P[..., 1] + 0.6, P[..., 2] + 1.9) * real[..., None]
    np.testing.assert_allclose(v, vectorise(Q.reshape(10, -1).astype(np.float32), var), rtol=1e-3, atol=2e-4)


def test_summary_uses_the_large_jet_radius():
    X = np.zeros((1, SLOTS, 4))
    X[0, :2] = _four_vectors([30.0, 10.0], [0.0, 0.0], [0.0, 0.4])
    s = dict(zip(SUMMARY_FEATURES, vectorise(X.reshape(1, -1).astype(np.float32), VARIANTS["topfeat7"])[0]))
    phic = np.arctan2(10 * np.sin(0.4), 30 + 10 * np.cos(0.4))
    dr = np.array([phic, 0.4 - phic])
    z = np.array([0.75, 0.25])
    assert s["les_houches_angularity"] == pytest.approx(float((z * np.sqrt(dr / 0.8)).sum()), rel=1e-4)
    assert s["mass"] == pytest.approx(np.sqrt(2 * 30 * 10 * (1 - np.cos(0.4))), rel=1e-3)
    other = summary_vectors(to_pt_eta_phi(X))  # radius 0.4 would give a different angularity
    assert other[0, SUMMARY_FEATURES.index("les_houches_angularity")] != pytest.approx(
        s["les_houches_angularity"], rel=1e-3
    )


def test_variant_dimensions():
    assert {n: v.d for n, v in VARIANTS.items()} == {"topjets150": 150, "topfeat7": 7, "topraw800": 800}


@pytest.mark.skipif(not HAVE_PLUGIN, reason="hdf5plugin not installed")
def test_layout_check_refuses_a_different_column_order(tmp_path):
    X = _jets(4)
    _fake_file(tmp_path / "ok.h5", X, np.zeros(4))
    with h5py.File(tmp_path / "ok.h5", "r") as f:
        check_layout(f["table"]["table"])
    with h5py.File(tmp_path / "ok.h5", "r+") as f:
        t = f["table"]["table"]
        t.attrs["values_block_0_kind"] = np.bytes_(bytes(t.attrs["values_block_0_kind"]).replace(b"'E_0'", b"'PX_0'"))
        with pytest.raises(JetError):
            check_layout(t)


@pytest.mark.skipif(not HAVE_PLUGIN, reason="hdf5plugin not installed")
def test_build_aligns_labels_and_is_reproducible(tmp_path):
    Xt, Xe = _jets(70, seed=1), _jets(30, seed=2)
    yt = (np.random.default_rng(3).random(70) < 0.5).astype(np.int64)
    ye = (np.random.default_rng(4).random(30) < 0.5).astype(np.int64)
    _fake_file(tmp_path / "train.h5", Xt, yt, ttv=0)
    _fake_file(tmp_path / "test.h5", Xe, ye, ttv=2)
    var = Variant("constituents", 6)
    rep = build(tmp_path / "train.h5", tmp_path / "test.h5", tmp_path / "a" / "j.hdf5", var)
    build(tmp_path / "train.h5", tmp_path / "test.h5", tmp_path / "b" / "j.hdf5", var)
    assert (tmp_path / "a" / "j.hdf5").read_bytes() == (tmp_path / "b" / "j.hdf5").read_bytes()
    assert (rep["n_train"], rep["n_test"], rep["d"]) == (70, 30, 18)
    assert rep["ttv_values"] == {"train": [0], "test": [2]}
    with h5py.File(tmp_path / "a" / "j.hdf5", "r") as f:
        np.testing.assert_array_equal(f["train_label"][:], yt)
        np.testing.assert_array_equal(f["test_label"][:], ye)
        np.testing.assert_array_equal(f["train_nconst"][:], (Xt[..., 0] > 0).sum(axis=1))
        np.testing.assert_array_equal(f["train"][:], vectorise(Xt.reshape(70, -1).astype(np.float32), var))
