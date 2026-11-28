"""Independent checks of the algebra, clone equivalence, and result integrity."""
import csv

import numpy as np
import pytest

from simulate import OUT, camera, fit, mixed_shift, randshift, rollout, sample, tip


def test_analytical_drift_and_correction():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 10000))
    a -= a.mean()
    a /= a.std()
    b -= b.mean()
    b -= np.dot(a, b) / np.dot(a, a) * a
    b /= b.std()
    for rho in (-1, 0, 0.5, 0.75, 1):
        v = rho * a + np.sqrt(1 - rho**2) * b
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            gain = np.var(alpha * a) - np.var(v - alpha * a)
            assert gain == pytest.approx(2 * alpha * rho - 1, abs=1e-12)
        for ratio in (0.5, 1, 1.5, 2):
            u = ratio * a
            gain = np.mean(v**2) - np.mean((v - u)**2)
            assert gain == pytest.approx(2 * ratio * rho - ratio**2, abs=1e-12)


def test_synchronized_clone_equivalence():
    rng = np.random.default_rng(11)
    q = sample(rng, 1800)
    w0 = fit(camera(q), tip(q), lam=0.015)
    shift = randshift(rng)
    x, y = camera(q, shift=shift), tip(q)
    shared = fit(x, y, prior=w0)
    self_clone = fit(x, y, prior=w0.copy())
    other_clone = fit(x, y, prior=w0.copy())
    np.testing.assert_array_equal(shared, self_clone)
    np.testing.assert_array_equal(shared, other_clone)
    q0, qg = sample(rng, 12), sample(rng, 12)
    noise = rng.normal(0, 0.025, (70, 12, 2))
    for alpha in (0, 0.75, 1):
        tied = rollout(shared, shared, q0, qg, alpha, noise)
        clones = rollout(self_clone, other_clone, q0, qg, alpha, noise)
        np.testing.assert_array_equal(tied[2], clones[2])


def test_camera_mixing_limits():
    rng = np.random.default_rng(42)
    a, b = randshift(rng), randshift(rng)
    for actual, expected in zip(mixed_shift(a, b, 0), b):
        np.testing.assert_allclose(actual, expected)
    for actual, expected in zip(mixed_shift(a, b, 1), a):
        np.testing.assert_allclose(actual, expected)


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def test_generated_results():
    for filename in ("drift_boundary.csv", "correction_boundary.csv"):
        for row in read(filename):
            assert float(row["gain"]) == pytest.approx(float(row["predicted_gain"]), abs=1e-10)
    for row in read("geometry.csv"):
        assert float(row["discrepancy_variance"]) == pytest.approx(float(row["predicted_variance"]), abs=1e-10)
    for row in read("kappa_summary.csv"):
        # Two-dimensional endpoint squared error sums two component MSEs.
        expected = 2 * (2 * float(row["uv"]) - float(row["u2"]))
        assert float(row["mse_gain"]) == pytest.approx(expected, abs=1e-10)
    rows = read("closed_loop_summary.csv")
    assert {r["architecture"] for r in rows} == {"shared", "frozen_target", "independent_drift", "uncorrected", "oracle"}
    assert {r["scenario"] for r in rows} == {"harmful_drift", "common_camera_correction"}
    assert "0.9" in {r["kappa"] for r in read("kappa_summary.csv")}


def test_partial_gain_bounds():
    from partial_sharing import gain
    x = np.arange(20., dtype=float).reshape(10,2)
    for c in (-.5, 0., .4, 1., 1.5):
        assert gain(x,c*x) == pytest.approx(np.clip(c,0,1))
        assert gain(x,c*x+5,centered=True) == pytest.approx(np.clip(c,0,1))
    assert gain(np.zeros_like(x),x)==0


def test_partial_heldout_and_oracle():
    for filename,keys,metric in [('partial_drift_seeds.csv',('seed','view','distance','alpha'),'variance'),('partial_correction_seeds.csv',('seed','kappa','direction'),'rmse')]:
        groups={}
        for r in read(filename):
            groups.setdefault(tuple(r[k] for k in keys),{})[r['architecture']]=r
            if not r['architecture'].startswith('direct'):
                assert 0<=float(r['gain'])<=1
            if filename.startswith('partial_drift'):
                assert float(r['variance'])==pytest.approx(float(r['predicted_variance']),abs=1e-12)
        for group in groups.values():
            bound=float(group['test_oracle_bound'][metric])
            for name in ('frozen','full','probe_8','probe_32','reference_2048'):
                assert bound <= float(group[name][metric])+1e-12
            assert int(group['probe_32']['n_probe'])==32


def test_operating_point_and_probe_budgets():
    for row in read("partial_closed_seeds.csv"):
        if row["architecture"] == "operating_point_mse_0":
            assert float(row["gain"]) == pytest.approx(float(row["alpha"]), abs=1e-12)
    rows = read("probe_budget_seeds.csv")
    assert {int(r["budget"]) for r in rows} == {1, 2, 4, 8, 32}
    for r in rows:
        assert int(r["target_labels"]) == (0 if r["architecture"] in ("frozen", "full") else int(r["budget"]))
        assert np.isfinite(float(r["rmse"]))


def test_rolled_closed_loop_bookkeeping():
    rows = read("roll_closed_seeds.csv")
    assert len(rows) == 40 * 2 * 3 * 5
    assert {int(r['view']) for r in rows} == {30, 60}
    assert {float(r['alpha']) for r in rows} == {.25, .5, .75}
    for r in rows:
        assert 0 <= float(r['gain']) <= 1
        assert int(r['n_probe']) == (32 if r['architecture'].endswith('0rad') else 0)
        assert np.isfinite(float(r['endpoint_rmse']))
    probes = read("roll_probe_moments.csv")
    assert len(probes) == 80
    for r in read("roll_boundary_check.csv"):
        view = r['view']
        same = [p for p in probes if p['view'] == view]
        cross = np.mean([float(p['cross']) for p in same])
        sq = np.mean([float(p['other_sq']) for p in same])
        margin = 2 * float(r['alpha']) * cross - sq
        assert float(r['predicted_mse_gain']) == pytest.approx(margin, abs=1e-14)
        predicted = 'full' if margin > 0 else 'frozen'
        observed = 'full' if float(r['full_rmse']) < float(r['frozen_rmse']) else 'frozen'
        assert r['predicted'] == predicted
        assert r['observed'] == observed
        assert r['agreement'] == str(predicted == observed)
    # Agreement is an experimental outcome, not a correctness assertion.
    assert len(read('roll_boundary_check.csv')) == 6
