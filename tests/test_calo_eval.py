"""Helpers of scripts/calo_cluster_eval.py and the dataset grouping of scripts/cross_dataset_table.py (issue #11)."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calo_cluster_eval as ev  # noqa: E402
import cross_dataset_table as cdt  # noqa: E402

XML = """<Bins><Bin pid="22"><Layer id="0" r_edges="0,5,10" n_bin_alpha="1"/><Layer id="1" r_edges="0,2,4,6" n_bin_alpha="2"/>
<Layer id="2" r_edges="0" n_bin_alpha="1"/><Layer id="3" r_edges="0,1" n_bin_alpha="1"/></Bin></Bins>"""


def test_layer_map_counts_bins_and_skips_empty_layers(tmp_path):
    f = tmp_path / "b.xml"
    f.write_text(XML)
    ctx = SimpleNamespace(xml=f, xml_sha=hashlib.sha256(XML.encode()).hexdigest(), cfg=SimpleNamespace(d=2 + 6 + 1))
    layers = ev.layer_map(ctx)
    assert [(L["id"], L["nr"], L["na"], L["start"], L["n"]) for L in layers] == [
        (0, 2, 1, 0, 2),
        (1, 3, 2, 2, 6),
        (3, 1, 1, 8, 1),
    ]
    ctx.xml_sha = "0" * 64
    with pytest.raises(SystemExit):
        ev.layer_map(ctx)


def test_layer_map_rejects_a_voxel_count_that_does_not_match_the_dataset(tmp_path):
    f = tmp_path / "b.xml"
    f.write_text(XML)
    ctx = SimpleNamespace(xml=f, xml_sha=hashlib.sha256(XML.encode()).hexdigest(), cfg=SimpleNamespace(d=368))
    with pytest.raises(AssertionError):
        ev.layer_map(ctx)


def test_hungarian_agreement_ignores_cluster_numbering():
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    perm = np.array([2, 0, 1])[a]  # same partition, different numbers
    ari, frac = ev.hungarian_agreement(perm, a, 3)
    assert ari == pytest.approx(1.0) and frac == pytest.approx(1.0)
    ari, frac = ev.hungarian_agreement(np.array([0, 1, 0, 1, 0, 1, 0]), a, 3)
    assert ari < 0.3 and frac < 1.0


def test_to_mev_undoes_zscore_then_log1p():
    rng = np.random.default_rng(0)
    mev = rng.gamma(1.0, 30.0, size=(500, 4)) * (rng.random((500, 4)) < 0.7)
    logs = np.log1p(mev)
    mean, std = logs.mean(0), logs.std(0)
    ctx = ev.Ctx.__new__(ev.Ctx)
    ctx._ms = (mean, std)
    z = (logs - mean) / std
    np.testing.assert_allclose(ctx.to_mev(z), mev, rtol=1e-9, atol=1e-9)
    assert (ctx.to_mev(np.full((1, 4), -50.0)) >= 0).all()  # never negative energy


def test_matched_budget_picks_the_first_measured_budget_at_or_after_the_median_crossing():
    ct = pd.DataFrame(
        {
            "k": 1024,
            "algo": "emeans",
            "backend": "reference",
            "seed": [0, 1, 2],
            "passes": [1.7, 1.9, 1.8],
            "crossed": True,
        }
    )
    assert ev.matched_budget(ct, 1024, "emeans") == 2.0
    ct.loc[0, "crossed"] = False  # a seed that never crossed: fall back to the largest budget
    assert ev.matched_budget(ct, 1024, "emeans") == ev.EPOCHS[-1]
    ct = ct.assign(crossed=True, passes=[1.0, 1.0, 1.0])
    assert ev.matched_budget(ct, 1024, "emeans") == 1.0


def test_parity_by_budget_reports_the_rows_the_reference_drops():
    base = dict(n=100, k=4, seed=0, algo="emeans", budget=2.0, batch_size=30)
    df = pd.DataFrame(
        [
            dict(base, backend="reference", test_mse=1.01, train_mse=1.0, n_updates=6),
            dict(base, backend="official", test_mse=1.00, train_mse=1.0, n_updates=8),
        ]
    )
    t = ev.parity_by_budget(df)
    assert t.dropped_row_share.iloc[0] == pytest.approx(0.10)  # 100 mod 30 = 10 rows
    assert t.median_test_diff_pct.iloc[0] == pytest.approx(1.0) and t.updates_official.iloc[0] == 8


def test_cross_dataset_groups_keep_detectors_apart_from_embeddings():
    assert cdt.group_of("calo1photons368") == cdt.group_of("calo1pions533") == "calorimeter voxel energies"
    assert cdt.group_of("higgs28") == "tabular physics features"
    assert cdt.group_of("glove100") == "embeddings"
    assert cdt.group_of("calo1photons368") != cdt.group_of("glove100")
    row = dict(
        dataset="calo1photons368",
        n=10,
        k=2,
        algo="emeans",
        backend="reference",
        seed=0,
        status="ok",
        budget=1.0,
        rel_test_vs_lloyd25_ref=-0.1,
        distance_computations=20.0,
    )
    t = cdt.table(pd.DataFrame([row, dict(row, budget=2.0, rel_test_vs_lloyd25_ref=-0.2, distance_computations=40.0)]))
    assert t.group.iloc[0] == "calorimeter voxel energies" and list(t.columns)[-1] == "group"
