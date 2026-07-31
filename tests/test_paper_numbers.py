"""Guard the JPCB manuscript's numbers against the dataset.

The jp-2026-02891b correction failed twice because prose numbers were edited
rather than re-derived. This test makes that failure mode loud: if
`benchmarks/systems.py` and the manuscript's asserted values ever disagree
again, the suite goes red.
"""

import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SCRIPT = PKG / "paper" / "recompute_paper_numbers.py"


def test_manuscript_numbers_reproduce_from_dataset():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True, text=True, cwd=str(PKG.parent),
    )
    assert proc.returncode == 0, (
        "Manuscript numbers no longer reproduce from benchmarks/systems.py.\n"
        "Do not send anything to the editor until this passes.\n\n" + proc.stdout
    )
