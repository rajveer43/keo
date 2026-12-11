import json

import h5py
import numpy as np
import pandas as pd
import pytest

from keo.config import ConfigError, parse_dataset_config
from keo.data.convert import ConvertError, ConvertSpec, convert
from keo.data.prep import apply_standardizer, fit_standardizer, prepare


def _table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"label": rng.integers(0, 2, n), "pt": rng.gamma(2.0, 50.0, n), "eta": rng.standard_normal(n), "tag": ["a"] * n}
    )


def test_csv_roundtrip_split_and_exclude(tmp_path):
    df = _table()
    src = tmp_path / "x.csv"
    df.to_csv(src, index=False)
    out = tmp_path / "x.hdf5"
    rep = convert(ConvertSpec(source=str(src), out=str(out), exclude=("label",), test_fraction=0.25, seed=3))
    assert rep["d"] == 2 and rep["features"] == ["pt", "eta"]  # string column skipped, label excluded
    assert rep["n_train"] + rep["n_test"] == 200 and rep["n_test"] == 50
    with h5py.File(out, "r") as f:
        train, test = f["train"][:], f["test"][:]
        assert train.dtype == np.float32 and train.shape == (150, 2) and test.shape == (50, 2)
        assert json.loads(f.attrs["report"])["seed"] == 3
    both = np.vstack([train, test]).astype(np.float64)
    np.testing.assert_allclose(np.sort(both[:, 0]), np.sort(df["pt"].to_numpy().astype(np.float32)), rtol=1e-6)


def test_split_is_deterministic_and_seed_sensitive(tmp_path):
    src = tmp_path / "x.csv"
    _table().to_csv(src, index=False)
    outs = []
    for i, seed in enumerate((1, 1, 2)):
        o = tmp_path / f"o{i}.hdf5"
        convert(ConvertSpec(source=str(src), out=str(o), exclude=("label",), seed=seed))
        with h5py.File(o, "r") as f:
            outs.append(f["test"][:])
    np.testing.assert_array_equal(outs[0], outs[1])
    assert not np.array_equal(outs[0], outs[2])


def test_non_finite_rows_dropped_and_counted(tmp_path):
    df = _table(100)
    df.loc[[4, 9], "pt"] = np.nan
    src = tmp_path / "x.parquet"
    df.to_parquet(src)
    rep = convert(ConvertSpec(source=str(src), out=str(tmp_path / "o.hdf5"), exclude=("label",)))
    assert rep["rows_dropped_non_finite"] == 2 and rep["rows_used"] == 98


def test_variable_length_lists_pad_and_truncate(tmp_path):
    df = pd.DataFrame({"const": [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0, 7.0]] * 10, "m": np.arange(30.0)})
    src = tmp_path / "jets.parquet"
    df.to_parquet(src)
    with pytest.raises(ConvertError, match="list_len"):
        convert(ConvertSpec(source=str(src), out=str(tmp_path / "a.hdf5")))
    rep = convert(
        ConvertSpec(source=str(src), out=str(tmp_path / "b.hdf5"), list_len=3, pad_value=-1.0, test_fraction=0.5)
    )
    assert rep["d"] == 4 and rep["features"][:3] == ["const[0]", "const[1]", "const[2]"]
    with h5py.File(tmp_path / "b.hdf5", "r") as f:
        rows = np.vstack([f["train"][:], f["test"][:]])
    padded = {tuple(r[:3]) for r in rows}
    assert padded == {(1.0, 2.0, -1.0), (3.0, -1.0, -1.0), (4.0, 5.0, 6.0)}  # truncated at 3, padded with -1


def test_headerless_csv_and_hdf5_array_sources(tmp_path):
    arr = np.random.default_rng(0).standard_normal((60, 5))
    csv = tmp_path / "raw.csv"
    np.savetxt(csv, arr, delimiter=",")
    rep = convert(ConvertSpec(source=str(csv), out=str(tmp_path / "c.hdf5"), header=False, exclude=("0",)))
    assert rep["d"] == 4 and rep["rows_in"] == 60
    h5 = tmp_path / "raw.h5"
    with h5py.File(h5, "w") as f:
        f["x"] = arr
    with pytest.raises(ConvertError, match="key"):
        convert(ConvertSpec(source=str(h5), out=str(tmp_path / "d.hdf5")))
    assert convert(ConvertSpec(source=str(h5), out=str(tmp_path / "d.hdf5"), key="x"))["d"] == 5


def test_bad_arguments(tmp_path):
    with pytest.raises(ConvertError, match="not found"):
        convert(ConvertSpec(source=str(tmp_path / "nope.csv"), out=str(tmp_path / "o.hdf5")))
    src = tmp_path / "x.csv"
    _table().to_csv(src, index=False)
    with pytest.raises(ConvertError, match="test_fraction"):
        convert(ConvertSpec(source=str(src), out=str(tmp_path / "o.hdf5"), test_fraction=1.0))
    with pytest.raises(ConvertError, match="not in source"):
        convert(ConvertSpec(source=str(src), out=str(tmp_path / "o.hdf5"), columns=("missing",)))


# ---------------------------------------------------------------- standardisation
def test_standardizer_fits_train_only_and_handles_constant_features():
    rng = np.random.default_rng(0)
    train = rng.normal([5.0, -3.0, 7.0], [2.0, 0.5, 0.0], size=(500, 3)).astype(np.float32)
    mean, std = fit_standardizer(train)
    assert std[2] == 1.0  # constant feature: scale 1, so it maps to exactly 0 and never divides by zero
    z = apply_standardizer(train, mean, std)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(z[:, :2].std(axis=0), 1.0, atol=1e-5)
    assert np.all(z[:, 2] == 0.0) and z.dtype == np.float32
    shifted = apply_standardizer(train + 10.0, mean, std)  # eval rows use the TRAIN statistics
    np.testing.assert_allclose(shifted[:, 0].mean(), 10.0 / std[0], rtol=1e-4)


def _local_cfg(path, **over):
    raw = {
        "name": "toyphys",
        "source": {"type": "local", "filename": path.name, "format": "hdf5", "train_key": "train", "eval_key": "test"},
        "d": 3,
        "n_train": 180,
        "n_eval": 20,
        "normalize": False,
        "standardize": True,
    }
    raw.update(over)
    return parse_dataset_config(raw)


def test_prepare_standardizes_end_to_end(tmp_path, monkeypatch):
    import keo.data.prep as prep_mod

    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal([10.0, -4.0, 0.0], [3.0, 0.1, 50.0], size=(200, 3)), columns=list("abc"))
    src = tmp_path / "t.csv"
    df.to_csv(src, index=False)
    out = tmp_path / "toy.hdf5"
    convert(ConvertSpec(source=str(src), out=str(out), test_fraction=0.1))
    cfg = _local_cfg(out)
    monkeypatch.setattr(prep_mod, "dataset_file", lambda c: out)
    p = prepare(cfg)
    assert p.report["standardize"] is True and p.report["standardizer"]["fitted_on"] == "train"
    np.testing.assert_allclose(p.train.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(p.train.std(axis=0), 1.0, atol=1e-4)
    assert p.val.shape[0] + p.test.shape[0] == 20


def test_config_accepts_local_and_rejects_conflicting_options(tmp_path):
    cfg = _local_cfg(tmp_path / "x.hdf5")
    assert cfg.standardize and cfg.source.type == "local" and cfg.source.url == ""
    with pytest.raises(ConfigError, match="mutually exclusive"):
        _local_cfg(tmp_path / "x.hdf5", normalize=True)
    with pytest.raises(ConfigError):  # a url source still needs its url
        parse_dataset_config(
            {
                "name": "t",
                "d": 1,
                "n_train": 1,
                "n_eval": 1,
                "source": {"type": "url", "filename": "x", "format": "hdf5", "train_key": "train", "eval_key": "test"},
            }
        )


def test_local_download_verifies_instead_of_fetching(tmp_path, monkeypatch):
    import keo.data.download as dl

    cfg = _local_cfg(tmp_path / "toy.hdf5")
    monkeypatch.setattr(dl, "data_dir", lambda: tmp_path)
    with pytest.raises(dl.DownloadError, match="local dataset"):
        dl.download(cfg)
    (tmp_path / "toyphys").mkdir(exist_ok=True)
    (tmp_path / "toyphys" / "toy.hdf5").write_bytes(b"abc")
    res = dl.download(cfg)
    assert res.downloaded is False and res.nbytes == 3


def test_same_inputs_give_identical_bytes_in_different_folders(tmp_path):
    """The pinned SHA-256 of a converted dataset must not depend on where it was built."""
    import hashlib

    src = tmp_path / "x.csv"
    _table().to_csv(src, index=False)
    digests = []
    for d in ("one", "two/deeper"):
        out = tmp_path / d / "x.hdf5"
        convert(ConvertSpec(source=str(src), out=str(out), exclude=("label",), seed=5))
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert digests[0] == digests[1]
