#!/usr/bin/env python3
"""`interp 2` (linear interpolation) on static taps: fixed engine (PIE/C kernels) against the float engine
with the same switch, and against the 4-point setting (must differ). Pd batch, needs numpy and the external.

    PD=/path/to/pd python3 tests/interptest.py    (TM_PATH=<dir>: where tapmatrix~ is)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msgtest import OUT, SR, P, errors, run, source  # noqa: E402

FRAMES = int(0.4 * SR)


def main():
    os.makedirs(OUT, exist_ok=True)
    p = P()
    sn = source(p)
    sns = []
    cfg = [("-fixed", 2), ("", 2), ("-fixed", 4)]       # fixed lin, float lin, fixed 4-point
    for k, (flags, ip) in enumerate(cfg):
        t = p.obj(f"tapmatrix~ {flags} 2 4 100".replace("  ", " "))
        p.c(sn, 0, t, 0)
        r = p.obj(f"r ctl{k}")
        p.c(r, 0, t, 0)
        s = p.obj("snake~ out 4")
        p.c(t, 0, s, 0)
        sns.append(s)
    sched = [(1, "; " + "; ".join(f"ctl{k} interp {ip}" for k, (_, ip) in enumerate(cfg)))]
    # every cell: its own delay with a fraction, gain; set once with no ramp (static from then on)
    row = " ".join(f"{3.01 + 0.77 * o + 0.31 * i:.4f} {0.4 - 0.05 * o}" for i in range(1) for o in range(4))
    sched.append((5, "; " + "; ".join(f"ctl{k} rowl 0 0 {row}" for k in range(3))))
    # then every 20 ms a new row with a 20 ms ramp: all cells move (delays change by about 1.3 samples)
    for n in range(1, 11):
        row = " ".join(f"{3.01 + 0.77 * o + 0.31 * i + 1.3 * n:.4f} {0.4 - 0.05 * o}"
                       for i in range(1) for o in range(4))
        sched.append((100 + 20 * n, "; " + "; ".join(f"ctl{k} rowl 0 20 {row}" for k in range(3))))

    def conn(tws):
        for k in range(3):
            for o in range(4):
                p.c(sns[k], o, tws[4 * k + o], 0)
    x, out = run(p, "interp", 12, FRAMES, sched, conn)
    s0 = int(0.1 * SR)
    s1 = int(0.2 * SR)                  # moving taps from here
    a, b, c = x[s0:, 0:4], x[s0:, 4:8], x[s0:, 8:12]

    def snr(u, v):
        return 10 * np.log10((u ** 2).sum() / (((u - v) ** 2).sum() + 1e-30))
    s_ab, s_ac = snr(b, a), snr(c, a)
    m_ab = snr(x[s1:, 4:8], x[s1:, 0:4])
    m_ac = snr(x[s1:, 8:12], x[s1:, 0:4])
    ok = m_ab > 60 and m_ac < 40 and s_ab > 60 and s_ac < 40 and np.abs(a).max() > 0.05 and not errors(out)
    print(f"{'PASS' if ok else 'FAIL'} interp 2: fixed vs float {s_ab:.1f} dB (want > 60), "
          f"fixed 2-point vs 4-point {s_ac:.1f} dB (want < 40: they differ); "
          f"moving: {m_ab:.1f} dB (want > 60), {m_ac:.1f} dB (want < 40)", errors(out)[:2])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
