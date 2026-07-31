#!/usr/bin/env python3
"""Recompute every load-bearing number in the JPCB manuscript from the dataset.

Why this exists
---------------
The jp-2026-02891b correction failed twice for the same structural reason: the
numbers in the prose were *edited* rather than *re-derived*. The July correction
reduced Table 1 to 26 rows but left bc1 and MR in `benchmarks/systems.py`, so
every rerun silently reused the retracted data -- and the "19 of 26" figure
offered to the editor as proof the conclusions survived was itself computed with
retracted points in. The real value is 18 of 26.

This script closes that failure mode. It derives each claim from
`benchmarks/systems.py` (the single source of truth) and checks it against the
value the corrected manuscript currently asserts. Any drift between dataset and
prose becomes a FAIL, so a third silent inconsistency cannot happen.

Usage
-----
    python paper/recompute_paper_numbers.py            # check, exit 1 on drift
    python paper/recompute_paper_numbers.py --verbose  # show recomputed detail

Exit code 0 means every asserted number in the manuscript reproduces from the
dataset. Nonzero means at least one does not -- read the FAIL rows before
sending anything to the editor.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO_PKG = Path(__file__).resolve().parents[1]
if str(REPO_PKG.parent) not in sys.path:
    sys.path.insert(0, str(REPO_PKG.parent))

from pcet_engine.benchmarks.systems import BENCHMARK_SYSTEMS  # noqa: E402
from pcet_engine.benchmarks import hierarchical_validation as hv  # noqa: E402

# ZPE tunnelling ceiling for a C-H/O-H stretch (kcal/mol -> KIE at 298 K).
ZPE_CEILING_KIE = 7.7

# Systems withdrawn 2026-07 for unverifiable experimental values. They must not
# reappear in the dataset; the whole second correction turned on this.
RETRACTED = ("bc1", "MR")


class Check:
    """One manuscript claim, its recomputed value, and whether they agree."""

    def __init__(self, label, claimed, actual, tol=0.0, fmt="{:.4g}"):
        self.label = label
        self.claimed = claimed
        self.actual = actual
        self.tol = tol
        self.fmt = fmt

    @property
    def ok(self) -> bool:
        if isinstance(self.claimed, (int, str)) and self.tol == 0.0:
            return self.claimed == self.actual
        return abs(float(self.actual) - float(self.claimed)) <= self.tol

    def row(self) -> str:
        f = (lambda v: v if isinstance(v, str) else self.fmt.format(v))
        status = "PASS" if self.ok else "FAIL"
        return f"  [{status}] {self.label:<52} claimed={f(self.claimed):>10}  recomputed={f(self.actual):>10}"


def ols(x, y):
    """Slope, intercept and their standard errors -- textbook OLS, no shortcuts."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    s2 = float(resid @ resid) / (n - 2)
    sxx = float(((x - x.mean()) ** 2).sum())
    se_b = math.sqrt(s2 / sxx)
    se_a = math.sqrt(s2 * (1.0 / n + x.mean() ** 2 / sxx))
    return b, a, se_b, se_a


def pearson(x, y):
    from scipy import stats
    r, p = stats.pearsonr(np.asarray(x, float), np.asarray(y, float))
    return float(r), float(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    checks: list[Check] = []
    names = list(BENCHMARK_SYSTEMS)

    # --- dataset integrity -------------------------------------------------
    checks.append(Check("benchmark system count", 26, len(names)))
    present = [r for r in RETRACTED if r in BENCHMARK_SYSTEMS]
    checks.append(Check("retracted systems absent from dataset", "none",
                        "none" if not present else ",".join(present)))

    # --- ZPE ceiling count (the figure that was wrong at 19) ---------------
    above = [n for n, s in BENCHMARK_SYSTEMS.items() if s.KIE_exp > ZPE_CEILING_KIE]
    checks.append(Check(f"systems with KIE_exp > {ZPE_CEILING_KIE}", 18, len(above)))

    # --- pooled delta_0 vs d_DA -------------------------------------------
    d_DA = [BENCHMARK_SYSTEMS[n].d_DA for n in names]
    d0 = [BENCHMARK_SYSTEMS[n].delta_0 for n in names]
    r, p = pearson(d_DA, d0)
    slope, intercept, se_slope, se_intercept = ols(d_DA, d0)
    checks.append(Check("pooled Pearson r (delta_0 vs d_DA)", 0.5426, r, tol=5e-4))
    checks.append(Check("pooled Pearson p", 0.00419, p, tol=5e-5, fmt="{:.5f}"))
    checks.append(Check("pooled OLS intercept", -0.460, intercept, tol=5e-3))
    checks.append(Check("pooled OLS slope", 0.308, slope, tol=5e-3))
    checks.append(Check("pooled OLS SE(intercept)", 0.2746, se_intercept, tol=5e-4))
    checks.append(Check("pooled OLS SE(slope)", 0.0974, se_slope, tol=5e-4))

    # --- hierarchical held-out prediction ---------------------------------
    res = hv.run(verbose=False)
    all26 = res["all26"] if "all26" in res else res["summary"]["all26"]
    non17 = res["nonslo17"] if "nonslo17" in res else res["summary"]["nonslo17"]
    checks.append(Check("hierarchical mean|log10|, all 26", 0.185, all26["le_hier"], tol=2e-3))
    checks.append(Check("pooled mean|log10|, all 26", 0.49, all26["le_pool"], tol=6e-3))
    checks.append(Check("ZPE mean|log10|, all 26", 0.58, all26["le_zpe"], tol=6e-3))
    checks.append(Check("hierarchical factor, all 26 (x)", 1.5,
                        10 ** all26["le_hier"], tol=0.05))
    checks.append(Check("pooled LOO mean|log10|, 17 non-SLO-1", 0.398,
                        non17["le_pool"], tol=3e-3))

    # The prose quotes these as *factors*, not as mean|log10|, and the factors are
    # what drifted: line 1593 asserted 1.7x/2.6x (the retired 28-set values) while
    # Table 1, the Discussion and the Conclusion all said 1.6x/2.5x. Guarding only
    # the log-mean let a self-contradicting manuscript pass 18/18. Guard the
    # rounded factor the reader actually sees.
    checks.append(Check("non-SLO-1 hierarchical mean|log10|", 0.191,
                        non17["le_hier"], tol=3e-3))
    checks.append(Check("non-SLO-1 hierarchical factor (x)", 1.6,
                        round(10 ** non17["le_hier"], 1), tol=0.001, fmt="{:.1f}"))
    checks.append(Check("non-SLO-1 pooled factor (x)", 2.5,
                        round(10 ** non17["le_pool"], 1), tol=0.001, fmt="{:.1f}"))

    # --- paired tests on the 17 non-SLO-1 systems -------------------------
    # Each test names its protocol explicitly. The original failure in this
    # manuscript was a statistic attached to the wrong protocol (a within-family
    # LOO presented as a pooled LOO stratified by chemistry), so an unlabelled
    # p-value here would reproduce the very error the correction fixed.
    from scipy import stats
    rows = res["rows"]
    ns = [x for x in rows if not x["name"].startswith("SLO-1")]
    checks.append(Check("non-SLO-1 count", 17, len(ns)))

    def paired_p(key_a, key_b):
        _, p_val = stats.ttest_rel([abs(x[key_a]) for x in ns],
                                   [abs(x[key_b]) for x in ns])
        return float(p_val)

    # The withdrawn claim: ZPE is NOT significantly better than the pooled
    # vibronic LOO on this subset (0.398 vs 0.279 -> p = 0.19, not p = 0.01).
    # Guard it so the parameter-free-win claim cannot creep back in.
    checks.append(Check("non-SLO-1 mean|log10|, ZPE", 0.279,
                        float(np.mean([abs(x["le_zpe"]) for x in ns])), tol=3e-3))
    checks.append(Check("non-SLO-1 paired t, POOLED LOO vs ZPE (p)", 0.19,
                        paired_p("le_pool", "le_zpe"), tol=5e-3, fmt="{:.4f}"))
    # The claim that does survive: hierarchical beats the pooled fit.
    checks.append(Check("non-SLO-1 paired t, HIERARCHICAL vs pooled (p)", 0.010,
                        paired_p("le_hier", "le_pool"), tol=1e-3, fmt="{:.4f}"))
    # Unguarded until 2026-07-29, and wrong in the prose: line 1593 carried
    # p = 0.25 from the 28-system run. The three pairwise tests are not
    # interchangeable, so each needs its own guard.
    checks.append(Check("non-SLO-1 paired t, HIERARCHICAL vs ZPE (p)", 0.11,
                        paired_p("le_hier", "le_zpe"), tol=5e-3, fmt="{:.4f}"))

    # --- all-26 model comparison, as quoted in the body text ---------------
    # Over ALL 26 rows, not the non-SLO-1 subset that paired_p() closes over.
    def paired_p_all(key_a, key_b):
        _, p_val = stats.ttest_rel([abs(x[key_a]) for x in rows],
                                   [abs(x[key_b]) for x in rows])
        return float(p_val)

    checks.append(Check("all-26 paired t, POOLED vs ZPE (p)", 0.34,
                        paired_p_all("le_pool", "le_zpe"), tol=5e-3, fmt="{:.4f}"))

    # --- prose guard -------------------------------------------------------
    # Everything above compares the dataset against values transcribed here by
    # hand. That is not the same as checking the manuscript, and the gap is not
    # hypothetical: the tables were recomputed on the 26-set while the body text
    # kept 28-set values (0.50/0.57, the 0.74 CI bound, p = 0.37, 1.7x/2.6x),
    # and every one of those passed a green run because nobody had transcribed
    # them. These patterns assert the prose itself, so text and dataset cannot
    # silently diverge again.
    tex = Path(__file__).resolve().parent / "pcet_benchmark_v8_corrected.tex"
    if tex.exists():
        body = tex.read_text()
        retired = {
            r"Vibronic-LOO~=~0\.50": "pooled baseline 0.50 (28-set; now 0.49)",
            r"ZPE~=~0\.57": "ZPE baseline 0.57 (28-set; now 0.58)",
            r"\|\s*=\s*0\.57\b": "ZPE mean|log10| stated as 0.57 (now 0.58)",
            r"0\.40--0\.74": "ZPE CI upper 0.74 (bootstrap gives 0.76)",
            r"\$p = 0\.37\$": "all-26 pooled-vs-ZPE p = 0.37 (now 0.34)",
            r"\$1\.7\\times\$ mean error": "non-SLO-1 hierarchical 1.7x (now 1.6x)",
            r"versus \$2\.6\\times\$": "non-SLO-1 pooled 2.6x (now 2.5x)",
            r"19 of 26": "tunnelling count 19 of 26 (now 18 of 26)",
            r"28 systems": "title/prose still says 28 systems",
        }
        for pat, why in retired.items():
            hits = len(re.findall(pat, body))
            checks.append(Check(f"prose free of: {why}", 0, hits))

    # --- report ------------------------------------------------------------
    print("=" * 104)
    print("JPCB jp-2026-02891b -- recomputation of every load-bearing number from benchmarks/systems.py")
    print("=" * 104)
    for c in checks:
        print(c.row())

    failed = [c for c in checks if not c.ok]
    print("-" * 104)
    print(f"  {len(checks) - len(failed)}/{len(checks)} manuscript claims reproduce from the dataset.")

    if args.verbose:
        print("\n  Systems above the ZPE ceiling "
              f"({len(above)}): {', '.join(sorted(above))}")
        print(f"  Dataset: {len(names)} systems -- {', '.join(sorted(names))}")

    if failed:
        print("\n  DRIFT DETECTED between dataset and manuscript prose:")
        for c in failed:
            print(f"    - {c.label}: manuscript says {c.claimed}, dataset gives {c.actual}")
        print("\n  Do not send anything to the editor until these agree.")
        return 1

    print("\n  No drift. Every asserted number re-derives from the 26-system dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
