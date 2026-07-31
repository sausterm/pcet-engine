"""Lock the hierarchical held-out predictive result reported in the paper.

The hierarchical model (per-class intercept + shared slope, strict
leave-one-out) must beat both the pooled regression and the ZPE ceiling, and
must reproduce the published headline numbers within tolerance.  These are
regression tests on a deterministic computation.
"""

import math

from pcet_engine.benchmarks.hierarchical_validation import (
    CLASSES,
    NAME2CLASS,
    _fit,
    run,
)
from pcet_engine.benchmarks.systems import BENCHMARK_SYSTEMS


def test_taxonomy_covers_all_26_systems_disjointly():
    # 26, not 28: "bc1" and "MR" were retracted 2026-07 for unverifiable
    # experimental data. Do not restore either the systems or the old counts.
    members = [n for ns in CLASSES.values() for n in ns]
    assert len(members) == 26
    assert set(members) == set(BENCHMARK_SYSTEMS)
    assert len(set(members)) == 26  # disjoint
    assert min(len(ns) for ns in CLASSES.values()) >= 2  # no singletons


def test_full_data_fit_structure():
    a, b = _fit(list(BENCHMARK_SYSTEMS))
    # single positive shared slope, physically sensible magnitude
    assert 0.10 < b < 0.30
    # class offsets ordered: hydride shortest, iron-oxo longest
    assert a["hydride"] < a["tyrosyl/phenoxyl"] < a["iron-oxo HAT"]


def test_hierarchical_beats_baselines_held_out():
    res = run(verbose=False)
    s = res["summary"]
    hier = s["all26"]["le_hier"]
    pool = s["all26"]["le_pool"]
    zpe = s["all26"]["le_zpe"]
    # Headline numbers (deterministic) within tolerance, recomputed on the
    # 26-system set after the 2026-07 retraction of "bc1" and "MR".
    # 28-system values were hier=0.215, pool=0.499, zpe=0.569.
    assert abs(hier - 0.185) < 0.02
    assert abs(pool - 0.494) < 0.02
    assert abs(zpe - 0.575) < 0.02
    # the central claim: hierarchical beats both baselines on the full set
    assert hier < pool
    assert hier < zpe
    # and on cross-chemistry (non-SLO) it beats the pooled regression
    assert s["nonslo17"]["le_hier"] < s["nonslo17"]["le_pool"]


def test_within_2x_counts():
    res = run(verbose=False)
    rows = res["rows"]
    thr = math.log10(2)
    hier2 = sum(abs(r["le_hier"]) < thr for r in rows)
    pool2 = sum(abs(r["le_pool"]) < thr for r in rows)
    assert hier2 >= 20  # 20/26 after the 2026-07 retraction (was 21/28)
    assert hier2 > pool2  # 20 vs 8
