"""CaloChallenge-style pipeline pieces (A62-A63): a pre-split source with a label vector, and the log1p / fraction transforms."""

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from keo.config import ConfigError, parse_dataset_config
from keo.data.convert import ConvertError, ConvertSpec, convert
from keo.data.prep import apply_transform, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert_physics_dataset as cli  # noqa: E402

ENERGIES = np.array([256.0, 512.0, 1024.0, 2048.0])


def _write(path, n, d=6, seed=0, id0=0, zero_rows=(), dup_of=None):
    """Showers whose column 0 is a unique row id, so any misalignment shows up as a wrong energy."""
    rng = np.random.default_rng(seed)
    X = rng.gamma(1.0, 20.0, size=(n, d)) * (rng.random((n, d)) < 0.6)
    X[:, 0] = np.arange(id0, id0 + n) + 1.0
    for r in zero_rows:
        X[r, :] = 0.0
    if dup_of is not None:  # eval rows that are copies of train rows: {eval_row: train_array_row}
        for er, row in dup_of.items():
            X[er] = row
    E = ENERGIES[np.arange(n) % len(ENERGIES)].reshape(-1, 1)
    with h5py.File(path, "w") as f:
        f["showers"] = X.astype(np.float64)
        f["incident_energies"] = E
    return X, E[:, 0]


def _spec(tmp_path, **kw):
    base = dict(
        source=str(tmp_path / "tr.hdf5"),
        eval_source=str(tmp_path / "ev.hdf5"),
        out=str(tmp_path / "o.hdf5"),
        key="showers",
        energy_key="incident_energies",
    )
    base.update(kw)
    return ConvertSpec(**base)


def test_eval_source_becomes_test_in_file_order_and_energies_align(tmp_path):
    Xt, Et = _write(tmp_path / "tr.hdf5", 50, seed=1)
    Xe, Ee = _write(tmp_path / "ev.hdf5", 20, seed=2, id0=1000)
    rep = convert(_spec(tmp_path))
    assert rep["n_train"] == 50 and rep["n_test"] == 20 and rep["test_fraction_ignored"] is True
    with h5py.File(tmp_path / "o.hdf5", "r") as f:
        np.testing.assert_array_equal(f["train"][:], Xt.astype(np.float32))  # no shuffling, no split
        np.testing.assert_array_equal(f["test"][:], Xe.astype(np.float32))
        assert f["train_energy"].dtype == np.float32 and f["test_energy"].dtype == np.float32
        np.testing.assert_array_equal(f["train_energy"][:], Et.astype(np.float32))
        np.testing.assert_array_equal(f["test_energy"][:], Ee.astype(np.float32))
        assert json.loads(f.attrs["spec"])["eval_source"] == "ev.hdf5"


def test_test_fraction_is_ignored_with_eval_source(tmp_path):
    _write(tmp_path / "tr.hdf5", 40)
    _write(tmp_path / "ev.hdf5", 10, seed=3, id0=500)
    for i, tf in enumerate((0.1, 0.9)):
        out = tmp_path / f"o{i}.hdf5"
        convert(_spec(tmp_path, out=str(out), test_fraction=tf))
        with h5py.File(out, "r") as f:
            assert f["test"].shape[0] == 10 and f["train"].shape[0] == 40
    rep = convert(_spec(tmp_path, test_fraction=1.5))  # an out-of-range value is not an error when it is ignored
    assert rep["test_fraction_ignored"] is True


def test_cli_eval_source_and_energy_key(tmp_path):
    _write(tmp_path / "tr.hdf5", 30)
    _write(tmp_path / "ev.hdf5", 8, seed=4, id0=900)
    out = tmp_path / "cli.hdf5"
    rc = cli.main(
        [
            str(tmp_path / "tr.hdf5"),
            "--eval-source",
            str(tmp_path / "ev.hdf5"),
            "--key",
            "showers",
            "--energy-key",
            "incident_energies",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    with h5py.File(out, "r") as f:
        assert f["train"].shape == (30, 6) and f["test"].shape == (8, 6) and f["test_energy"].shape == (8,)


def test_single_source_unchanged_and_old_attribute_layout_kept(tmp_path):
    """HIGGS-style conversions must rebuild byte-for-byte: no new keys appear when the new options are unused."""
    import pandas as pd

    df = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) ** 2})
    src = tmp_path / "x.csv"
    df.to_csv(src, index=False)
    rep = convert(ConvertSpec(source=str(src), out=str(tmp_path / "o.hdf5"), seed=2))
    assert list(rep) == [
        "source",
        "format",
        "rows_in",
        "d",
        "rows_dropped_non_finite",
        "rows_used",
        "n_train",
        "n_test",
        "seed",
        "test_fraction",
        "features",
    ]
    with h5py.File(tmp_path / "o.hdf5", "r") as f:
        assert set(f.keys()) == {"train", "test"}
        assert set(json.loads(f.attrs["spec"])) == {
            "source",
            "fmt",
            "key",
            "columns",
            "exclude",
            "list_len",
            "pad_value",
            "test_fraction",
            "seed",
            "max_rows",
            "header",
        }


def test_single_source_with_energy_key_splits_labels_with_rows(tmp_path):
    X, E = _write(tmp_path / "tr.hdf5", 60, seed=5)
    convert(
        ConvertSpec(
            source=str(tmp_path / "tr.hdf5"),
            out=str(tmp_path / "o.hdf5"),
            key="showers",
            energy_key="incident_energies",
            test_fraction=0.25,
            seed=1,
        )
    )
    with h5py.File(tmp_path / "o.hdf5", "r") as f:
        for side in ("train", "test"):
            ids = f[side][:, 0].astype(int) - 1
            np.testing.assert_array_equal(f[side + "_energy"][:], E[ids].astype(np.float32))


def test_bad_inputs(tmp_path):
    _write(tmp_path / "tr.hdf5", 10)
    with pytest.raises(ConvertError, match="eval source not found"):
        convert(_spec(tmp_path))
    _write(tmp_path / "ev.hdf5", 5, d=4)
    with pytest.raises(ConvertError, match="different feature columns"):
        convert(_spec(tmp_path))
    with pytest.raises(ConvertError, match="energy_key"):
        convert(_spec(tmp_path, energy_key="nope"))


def test_conversion_is_byte_identical_in_different_folders(tmp_path):
    digests = []
    for d in ("one", "two/deeper"):
        base = tmp_path / d
        base.mkdir(parents=True)
        _write(base / "tr.hdf5", 30, seed=7)
        _write(base / "ev.hdf5", 9, seed=8, id0=300)
        convert(
            ConvertSpec(
                source=str(base / "tr.hdf5"),
                eval_source=str(base / "ev.hdf5"),
                out=str(base / "o.hdf5"),
                key="showers",
                energy_key="incident_energies",
            )
        )
        digests.append(hashlib.sha256((base / "o.hdf5").read_bytes()).hexdigest())
    assert digests[0] == digests[1]
    with h5py.File(tmp_path / "one" / "o.hdf5", "r") as f:
        assert (
            "/" not in json.loads(f.attrs["spec"])["source"] and "/" not in json.loads(f.attrs["spec"])["eval_source"]
        )


# ---------------------------------------------------------------- transforms
def test_transforms_values_and_all_zero_rows():
    X = np.array([[0.0, 0.0, 0.0], [1.0, 3.0, 0.0], [255.0, 0.0, 0.0]])
    np.testing.assert_array_equal(apply_transform(X, "none"), X)
    np.testing.assert_allclose(apply_transform(X, "log1p"), np.log1p(X), rtol=0, atol=0)
    f = apply_transform(X, "fraction")
    np.testing.assert_allclose(f, [[0, 0, 0], [0.25, 0.75, 0], [1, 0, 0]])
    for name in ("none", "log1p", "fraction"):
        out = apply_transform(X, name)
        assert np.all(out[0] == 0.0) and np.isfinite(out).all()  # an all-zero shower stays all-zero, no 0/0
    np.testing.assert_allclose(apply_transform(X, "fraction").sum(axis=1), [0.0, 1.0, 1.0])


def test_transforms_work_in_float64_and_reject_bad_input():
    x32 = np.array([[1e-3, 1.2345678e6]], dtype=np.float32)
    out = apply_transform(x32, "log1p")
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, np.log1p(x32.astype(np.float64)))  # not log1p in float32 then widened
    assert apply_transform(x32, "fraction").dtype == np.float64
    with pytest.raises(ValueError, match="> -1"):
        apply_transform(np.array([[-1.0]]), "log1p")
    with pytest.raises(ValueError, match="non-negative"):
        apply_transform(np.array([[-0.5, 1.0]]), "fraction")
    with pytest.raises(ValueError, match="unknown"):
        apply_transform(x32, "sqrt")


# ---------------------------------------------------------------- prepare(): dedup, energies, preprocessing
def _prepared(tmp_path, monkeypatch, **over):
    import keo.data.prep as prep_mod

    Xt, Et = _write(tmp_path / "tr.hdf5", 120, seed=11, zero_rows=(3,))
    dup = {2: Xt[10], 7: Xt[50]}  # two eval rows that also occur in train
    Xe, Ee = _write(tmp_path / "ev.hdf5", 40, seed=12, id0=10_000, zero_rows=(5,), dup_of=dup)
    # a duplicated row carries its own energy label in the eval file; that is fine, the row is dropped
    out = tmp_path / "calo.hdf5"
    convert(
        ConvertSpec(
            source=str(tmp_path / "tr.hdf5"),
            eval_source=str(tmp_path / "ev.hdf5"),
            out=str(out),
            key="showers",
            energy_key="incident_energies",
        )
    )
    raw = {
        "name": "calotoy",
        "source": {
            "type": "local",
            "filename": out.name,
            "format": "hdf5",
            "train_key": "train",
            "eval_key": "test",
            "train_energy_key": "train_energy",
            "eval_energy_key": "test_energy",
        },
        "d": 6,
        "n_train": 120,
        "n_eval": 40,
        "normalize": False,
        "standardize": True,
        "transform": "log1p",
        "dedup_keep_all_zero": True,
    }
    raw.update(over)
    cfg = parse_dataset_config(raw)
    monkeypatch.setattr(prep_mod, "dataset_file", lambda c: out)
    return prepare(cfg), Xt, Et, Xe, Ee


def test_prepare_log1p_zscore_keeps_zero_rows_and_aligns_energies(tmp_path, monkeypatch):
    p, Xt, Et, Xe, Ee = _prepared(tmp_path, monkeypatch)
    r = p.report
    assert r["dedup"]["eval_removed_present_in_train"] == 2 and r["sizes"] == {"train": 120, "val": 19, "test": 19}
    assert r["raw_all_zero_rows"] == {"train": 1, "eval": 1}  # kept, not removed
    assert r["dedup"]["eval_all_zero_kept_by_rule"] == 1 and r["dedup"]["eval_kept"] == 38
    assert p.train_energy is not None and p.train_energy.shape[0] == 120
    # row ids survive in the raw file; recover them through val_rows/test_rows and check the label belongs to the row
    for rows, energy, X in ((p.val_rows, p.val_energy, p.val), (p.test_rows, p.test_energy, p.test)):
        assert X.shape[0] == rows.shape[0] == energy.shape[0]
        np.testing.assert_array_equal(energy, Ee[rows].astype(np.float32))
        assert not np.isin(rows, [2, 7]).any()  # the train-duplicates are gone
    assert set(p.val_rows) | set(p.test_rows) == set(range(40)) - {2, 7}
    np.testing.assert_allclose(p.train.mean(axis=0), 0.0, atol=1e-4)
    st = r["standardizer"]
    assert st["max_abs_z"] > 0 and 0 <= st["max_abs_z_feature"] < 6
    assert sum(r["energy_counts"]["train"].values()) == 120


def test_prepare_transform_runs_after_dedup_and_before_standardise(tmp_path, monkeypatch):
    p, Xt, *_ = _prepared(tmp_path, monkeypatch, standardize=False)
    assert p.train.dtype == np.float32
    np.testing.assert_array_equal(p.train, np.log1p(Xt.astype(np.float32).astype(np.float64)).astype(np.float32))
    p2, *_ = _prepared(tmp_path, monkeypatch, standardize=False, transform="none")
    np.testing.assert_array_equal(p2.train, Xt.astype(np.float32))
    p3, *_ = _prepared(tmp_path, monkeypatch, standardize=False, transform="fraction")
    sums = p3.train.sum(axis=1)
    assert np.allclose(sums[sums > 0], 1.0, atol=1e-6) and (sums == 0).sum() == 1


def test_prepare_is_deterministic(tmp_path, monkeypatch):
    a, *_ = _prepared(tmp_path, monkeypatch)
    b, *_ = _prepared(tmp_path, monkeypatch)
    np.testing.assert_array_equal(a.test, b.test)
    np.testing.assert_array_equal(a.test_rows, b.test_rows)
    np.testing.assert_array_equal(a.test_energy, b.test_energy)


# ---------------------------------------------------------------- config
def test_config_transform_energy_and_shared_folder():
    base = {
        "name": "t",
        "d": 3,
        "n_train": 5,
        "n_eval": 2,
        "normalize": False,
        "source": {"type": "local", "filename": "x.hdf5", "format": "hdf5", "train_key": "train", "eval_key": "test"},
    }
    cfg = parse_dataset_config(base)
    assert cfg.transform == "none" and cfg.source.train_energy_key == "" and cfg.source.data_dir == ""
    with pytest.raises(ConfigError, match="transform"):
        parse_dataset_config({**base, "transform": "sqrt"})
    with pytest.raises(ConfigError, match="normalize"):
        parse_dataset_config({**base, "normalize": True, "transform": "log1p"})
    with pytest.raises(ConfigError, match="both"):
        parse_dataset_config({**base, "source": {**base["source"], "train_energy_key": "train_energy"}})


def test_data_dir_lets_variants_share_one_file(tmp_path, monkeypatch):
    import keo.data.download as dl

    monkeypatch.setattr(dl, "data_dir", lambda: tmp_path)
    base = {
        "d": 3,
        "n_train": 5,
        "n_eval": 2,
        "normalize": False,
        "source": {"type": "local", "filename": "x.hdf5", "format": "hdf5", "train_key": "train", "eval_key": "test"},
    }
    a = parse_dataset_config({**base, "name": "main"})
    b = parse_dataset_config({**base, "name": "variant", "source": {**base["source"], "data_dir": "main"}})
    assert dl.dataset_file(a) == dl.dataset_file(b) == tmp_path / "main" / "x.hdf5"


def test_default_dedup_removes_an_all_zero_eval_row_that_matches_a_train_row(tmp_path, monkeypatch):
    """The rule is opt-in: without it an all-zero eval row is an exact copy of an all-zero train row and is dropped."""
    p, *_ = _prepared(tmp_path, monkeypatch, dedup_keep_all_zero=False)
    assert p.report["dedup"]["eval_removed_present_in_train"] == 3 and p.report["dedup"]["eval_kept"] == 37
    assert 5 not in set(p.val_rows) | set(p.test_rows)  # the zero row is gone


def test_keep_all_zero_keeps_repeated_zero_rows_but_still_dedups_others():
    from keo.data.prep import dedup_eval_against_train

    train = np.array([[0.0, 0.0], [1.0, 2.0]])
    ev = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]])
    keep, rep = dedup_eval_against_train(train, ev, keep_all_zero=True)
    assert (
        keep.tolist() == [0, 1, 3]
        and rep["eval_removed_present_in_train"] == 1
        and rep["eval_removed_internal_duplicates"] == 1
    )
    keep, _ = dedup_eval_against_train(train, ev, keep_all_zero=False)
    assert keep.tolist() == [3]


# ---------------------------------------------------------------- per-k run entries (A65: o-means settings differ by k)
def test_run_entry_can_be_restricted_to_some_k_and_old_identities_do_not_change():
    from keo.bench.experiment import BASELINE_REF_KEY, expand, parse_experiment_config

    ds = parse_dataset_config(
        {
            "name": "t",
            "d": 8,
            "n_train": 100_000,
            "n_eval": 10,
            "normalize": False,
            "source": {
                "type": "local",
                "filename": "x.hdf5",
                "format": "hdf5",
                "train_key": "train",
                "eval_key": "test",
            },
        }
    )
    raw = {
        "name": "e",
        "dataset": "t",
        "n": [None],
        "k": [256, 1024],
        "seeds": [0],
        "runs": [
            {"algo": "lloyd", "budgets": [1, 25]},
            {"algo": "omeans", "budgets": [1], "params": {"cell_size": 8}, "k": [256]},
            {"algo": "omeans", "budgets": [1], "params": {"cell_size": 32}, "k": [1024]},
        ],
    }
    exp = parse_experiment_config(raw)
    got = sorted((u.k, u.spec.algo, u.spec.params.get("cell_size")) for u in expand(exp, ds).units)
    assert got == [(256, "lloyd", None), (256, "omeans", 8), (1024, "lloyd", None), (1024, "omeans", 32)]
    assert exp.as_dict()["runs"][0].get("k") is None and exp.as_dict()["runs"][1]["k"] == [256]
    unrestricted = parse_experiment_config({**raw, "runs": raw["runs"][:2]}).runs[0]
    assert unrestricted.key == BASELINE_REF_KEY  # the identity (and so every stored cell id) is unchanged
    assert "k" not in parse_experiment_config({**raw, "runs": raw["runs"][:1]}).as_dict()["runs"][0]
