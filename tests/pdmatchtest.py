#!/usr/bin/env python3
"""The compiled tapmatrix~ external against the Pd abstraction (tapmatrix~.pd): same patch, same
messages, the outputs must match sample by sample.

    PD=/path/to/pd python3 tests/pdmatchtest.py     (needs numpy and the compiled external in this folder's parent)

Scenarios: tap, row, rowl, clear <in>, jump (dip), xfade, xfademode 1 + jump, two xfades in one block,
a row during a fade, first-out. Skipped (exit 0) when there is no compiled external to compare with.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile

import numpy as np

import msgtest as m

# ramp times are whole multiples of the block (64 samples = 1.333 ms: 20 / 40 / 60 ms), the external rounds to blocks
TOL = 1e-5  # |C - Pd| relative to the peak of the output
# an xfade during a running fade: the abstraction takes the old tap's state from the previous block (snapshot~)
TOL_SCENARIO = {"xfade": 2e-3}

# a jump that changes nothing must not dip (C external and abstraction): same output as without the jump
NODIP_SETUP = (10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g")
NODIP_JUMP = (100, "; ctl jump 0 20 d g")


SCENARIOS = {
    "tap": [(10, "; ctl tap 0 0 5 0.5; ctl tap 1 1 9 0.8 20; ctl tap 0 2 3.25 -0.5 0"),
            (60, "; ctl tap 0 0 12.5 0.25 20; ctl ramp 40; ctl tap 1 1 4 0.6")],
    "row": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
            (80, "; d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl row 0 40 d2 g2")],
    "rowl": [(10, "; ctl rowl 0 0 5 0.5 9 0.8 3 0.6"), (80, "; ctl rowl 1 20 2 1 7.5 0.4 3 0.1")],
    "clear": [(10, "; ctl rowl 0 0 5 0.5 9 0.8 3 0.6; ctl rowl 1 0 4 1 8 0.5 2 0.3"), (80, "; ctl clear 0")],
    "jump": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
             (100, "; d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl jump 0 20 d2 g2"),
             (105, "; d2 0 30.25 4.5 2; g2 0 0.6 1 0.4; ctl row 0 60 d2 g2")],
    "xfade": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
              (100, "; d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl xfade 0 20 d2 g2"),
              (112, "; d 0 6 8 2; g 0 0.4 0.7 0.5; ctl xfade 0 40 d g")],
    "xfademode": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g; ctl xfademode 1"),
                  (100, "; d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl jump 0 20 d2 g2"),
                  (140, "; ctl xfademode 0; ctl jump 0 20 d g")],
    "xfade twice": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
                    (100, "; dx 0 7 7 7; gx 0 0.3 0.3 0.3; ctl xfade 0 20 dx gx; "
                          "d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl xfade 0 20 d2 g2")],
    "interp 2": [(5, "; ctl interp 2"), (10, "; d 0 5.3 9.7 3.25; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
                 (80, "; d2 0 21.5 3.6 4.75; g2 0 0.9 0.3 0.2; ctl row 0 40 d2 g2"),
                 (160, "; ctl interp 4"), (180, "; ctl row 0 40 d g")],
    "jump unchanged then changed": [NODIP_SETUP, NODIP_JUMP,
                                    (160, "; d2 0 5 9 3.5; g2 0 0.5 0.8 0.6; ctl jump 0 20 d2 g2"),
                                    (260, "; ctl jump 0 20 d2 g2"), (300, "; dx 0 5 9 3.5; gx 0 0 0.8 0.6; ctl jump 0 20 dx gx 0")],
    "first-out": [(10, "; d 0 5 9 3; g 0 0.5 0.8 0.6; ctl row 0 0 d g"),
                  (100, "; d2 0 21.5 3.25 3; g2 0 0.9 0 0.2; ctl xfade 0 20 d2 g2 1"),
                  (150, "; ctl jump 0 20 d g 2")],
}


def nodip_check(label):
    xj, ej = m.build("nodip_j", [NODIP_SETUP, NODIP_JUMP], 4)
    xr, er = m.build("nodip_r", [NODIP_SETUP], 4)
    n = min(len(xj), len(xr))
    err = np.abs(xj[:n] - xr[:n]).max() / max(np.abs(xr).max(), 1e-9)
    good = err < 1e-9 and not ej and not er
    print(f"{'PASS' if good else 'FAIL'} {label}: jump without change = no dip: {err:.1e}", (ej + er)[:2])
    return good


def main():
    ext = glob.glob(os.path.join(m.ROOT, "tapmatrix~.pd_*")) + glob.glob(os.path.join(m.ROOT, "tapmatrix~.dll"))
    if not ext:
        print("SKIP: no compiled tapmatrix~ in", m.ROOT)
        return 0
    os.makedirs(m.OUT, exist_ok=True)
    abs_dir = tempfile.mkdtemp(prefix="tmabs")
    for f in glob.glob(os.path.join(m.ROOT, "tapmatrix*.pd")):
        shutil.copy(f, abs_dir)
    m.TM_PATH = m.ROOT
    ok = nodip_check("C")
    m.TM_PATH = abs_dir
    ok &= nodip_check("Pd")
    try:
        for name, sched in SCENARIOS.items():
            m.TM_PATH = m.ROOT
            xc, ec = m.build("match_c", sched, 4)
            m.TM_PATH = abs_dir
            xp, ep = m.build("match_pd", sched, 4)
            peak = max(np.abs(xc).max(), 1e-9)
            err = np.abs(xc - xp).max() / peak
            good = err < TOL_SCENARIO.get(name, TOL) and peak > 1 and not ec and not ep
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} C == Pd: {name}: max |C - Pd| {err:.1e} of peak {peak:.0f}", (ec + ep)[:2])
    finally:
        shutil.rmtree(abs_dir, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
