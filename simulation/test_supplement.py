"""Executable checks for the V16 supplemental simulations and analyses."""

import csv
from pathlib import Path
import shutil

import numpy as np
import pytest

import dp_misgrounding as dp
import review_analysis as analysis
import simulate as s

RESULTS = Path(__file__).parent / "results"


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_proprioceptive_misgrounding_algebra():
    """For a biased anchor, full transfer minimizes incremental imitation error."""
    bias = np.array([0.06, -0.035])
    for alpha in np.linspace(0, 1, 5):
        for fraction in (0.25, 0.5, 1.0):
            def error(gain):
                return (fraction * (gain - alpha) - (1 - alpha)) * bias

            frozen = np.linalg.norm(error(0))
            shared = np.linalg.norm(error(1))
            assert frozen - shared == pytest.approx(fraction * np.linalg.norm(bias))
            assert all(shared <= np.linalg.norm(error(c)) + 1e-14 for c in np.linspace(0, 1, 21))


def test_misgrounding_rollout_identity_and_visual_limit():
    """Identity proprioception reproduces the original controller; alpha=1 ignores it."""
    rng = np.random.default_rng(42)
    qtrain = s.sample(rng, 1800)
    w = s.fit(s.camera(qtrain), s.tip(qtrain), lam=0.015)
    q0, qg = s.sample(rng, 12), s.sample(rng, 12)
    noise = rng.normal(0, s.NOISE_SD, (s.STEPS, 12, 2))
    for alpha in dp.ALPHAS:
        expected = s.rollout(w, w, q0, qg, alpha, noise)[0]
        actual = dp.rollout(w, w, q0, qg, alpha, noise, lambda p: p)
        assert actual == pytest.approx(expected, abs=1e-12)
    biased = dp.rollout(w, w, q0, qg, 1.0, noise, lambda p: p + 0.1)
    assert biased == pytest.approx(s.rollout(w, w, q0, qg, 1.0, noise)[0], abs=1e-12)


def test_misgrounding_script_reproduces_seed_zero(tmp_path, monkeypatch):
    """Execute the supplied script for one seed without changing its archived inputs."""
    monkeypatch.setattr(s, "N", 1)
    monkeypatch.setattr(dp, "__file__", str(tmp_path / "dp_misgrounding.py"))
    dp.main()
    generated = rows(tmp_path / "dp_misgrounding_seeds.csv")
    archived = [r for r in rows(RESULTS / "dp_misgrounding_seeds.csv") if r["seed"] == "0"]
    assert len(generated) == len(archived) == 2 * 5 * 5
    for a, b in zip(generated, archived):
        assert (a["kind"], a["seed"], a["alpha"], a["architecture"]) == (
            b["kind"], b["seed"], b["alpha"], b["architecture"]
        )
        for k in ("proprioceptive_bias_rms", "endpoint_rmse"):
            assert float(a[k]) == pytest.approx(float(b[k]), rel=1e-10, abs=1e-12)


def test_review_analysis_regenerates_supplement(tmp_path, monkeypatch):
    """Exercise the complete analysis on copied seeds and compare every generated row."""
    for name in (
        "dp_misgrounding_seeds.csv", "closed_loop_seeds.csv", "roll_closed_seeds.csv",
        "partial_closed_seeds.csv", "probe_budget_seeds.csv", "roll_probe_moments.csv",
    ):
        shutil.copyfile(RESULTS / name, tmp_path / name)
    monkeypatch.setattr(analysis, "ROOT", tmp_path / "source")
    monkeypatch.setattr(analysis, "R", tmp_path)
    analysis.main()
    for name in ("v16_misgrounding_summary.csv", "v16_paired_intervals.csv", "v16_seed_sign_check.csv"):
        generated, archived = rows(tmp_path / name), rows(RESULTS / name)
        assert len(generated) == len(archived)
        for a, b in zip(generated, archived):
            assert a.keys() == b.keys()
            for k, v in a.items():
                if v == b[k]:
                    continue
                assert float(v) == pytest.approx(float(b[k]), rel=1e-10, abs=1e-12)
    for name in ("v16_table1_rows.tex", "v16_table2a_rows.tex", "v16_table2b_rows.tex"):
        assert (tmp_path / name).read_text() == (RESULTS / name).read_text()
    assert (tmp_path / "v16_drift_sources.png").stat().st_size > 0
    signs = rows(tmp_path / "v16_seed_sign_check.csv")
    assert len(signs) == 240
    assert len({r["seed"] for r in signs}) == 40
    assert sum(r["agreement"] == "True" for r in signs) == 233
    assert sum(r["observed_full"] == "False" for r in signs) == 182
