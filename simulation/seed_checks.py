"""Per-seed checks on the archived v15 results (review check).

Drop into simulation/ and run: python seed_checks.py
Reads results/*.csv only. Paired 95% intervals use the Student t quantile.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

R = Path(__file__).parent / "results"


def read(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    T = student_t.ppf(0.975, len(d) - 1)
    return f"{m:+.5f} [{m - T * se:+.5f}, {m + T * se:+.5f}] better in {int((d < 0).sum())}/{len(d)} seeds"


def table1():
    d = defaultdict(dict)
    for r in read("closed_loop_seeds.csv"):
        d[(r["scenario"], r["architecture"], float(r["alpha"]))][int(r["seed"])] = float(r["endpoint_rmse"])
    print("Table 1, harmful drift: shared minus frozen")
    for a in (0, .25, .5, .75, 1):
        s_ = [d[("harmful_drift", "shared", a)][i] for i in range(40)]
        f_ = [d[("harmful_drift", "frozen_target", a)][i] for i in range(40)]
        print(f"  alpha {a:<4} shared {np.mean(s_):.5f} sd {np.std(s_, ddof=1):.5f} | {paired(s_, f_)}")
    return d


def table2a(d1):
    p = defaultdict(dict)
    for r in read("partial_closed_seeds.csv"):
        p[(r["architecture"], float(r["alpha"]))][int(r["seed"])] = float(r["endpoint_rmse"])
    print("\nTable 1 (seeds 1000+) against Table 2A 0-degree rows (seeds 8100+), full sharing")
    for a in (.25, .5, .75):
        x = np.array(list(d1[("harmful_drift", "shared", a)].values()))
        y = np.array(list(p[("full", a)].values()))
        se = np.sqrt(x.var(ddof=1) / 40 + y.var(ddof=1) / 40)
        print(f"  alpha {a}: {x.mean():.5f} vs {y.mean():.5f}, gap {(x.mean() - y.mean()) / se:.2f} SE, seed CV {x.std(ddof=1) / x.mean():.2f}")

    d = defaultdict(dict)
    for r in read("roll_closed_seeds.csv"):
        d[(int(r["view"]), float(r["alpha"]), r["architecture"])][int(r["seed"])] = float(r["endpoint_rmse"])
    pm = {(int(r["view"]), int(r["seed"])): r for r in read("roll_probe_moments.csv")}
    print("\nTable 2A rolled rows: uncentered partial gain against each endpoint, and the per-seed sign check")
    agree = always_frozen = total = 0
    for v in (30, 60):
        for a in (.25, .5, .75):
            A = {k: np.array([d[(v, a, k)][i] for i in range(40)]) for k in ("frozen", "full", "uncentered_0rad")}
            ok = 0
            for i in range(40):
                margin = 2 * a * float(pm[(v, i)]["cross"]) - float(pm[(v, i)]["other_sq"])
                ok += (margin > 0) == (A["full"][i] < A["frozen"][i])
            full_wins = int((A["full"] < A["frozen"]).sum())
            agree, always_frozen, total = agree + ok, always_frozen + 40 - full_wins, total + 40
            both = int((A["uncentered_0rad"] < np.minimum(A["frozen"], A["full"])).sum())
            print(f"  roll {v} alpha {a}: vs frozen {paired(A['uncentered_0rad'], A['frozen'])}")
            print(f"                     vs full   {paired(A['uncentered_0rad'], A['full'])}")
            print(f"                     beats both in {both}/40 seeds | sign check {ok}/40, full wins {full_wins}/40")
    print(f"  per-seed sign check overall {agree}/{total}; always-frozen rule {always_frozen}/{total}")


def table2b():
    d = defaultdict(dict)
    for r in read("probe_budget_seeds.csv"):
        d[(float(r["kappa"]), r["direction"], int(r["budget"]), r["architecture"])][int(r["seed"])] = float(r["rmse"])
    print("\nTable 2B: estimated-gain prior against W0 prior and against the full prior (c = 1)")
    for k in (0., .75, 1.):
        for dr in ("self_to_other", "grounded_other_to_self"):
            print(f"  kappa {k} {dr}")
            for n in (1, 2, 4, 8, 32):
                g = lambda a: [d[(k, dr, n, a)][i] for i in range(40)]
                print(f"    n={n:<2} W0 {np.mean(g('direct_w0')):.5f} transfer {np.mean(g('direct_transfer')):.5f} full-prior {np.mean(g('direct_full_prior')):.5f}")
                print(f"         transfer - W0:         {paired(g('direct_transfer'), g('direct_w0'))}")
                print(f"         transfer - full-prior: {paired(g('direct_transfer'), g('direct_full_prior'))}")


if __name__ == "__main__":
    table2a(table1())
    table2b()
