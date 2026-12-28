"""Rigorous geometry bounds for a sample on the peanut r(theta) = 1 + a cos(2 theta).

The sample is given by arc-length fractions f_i (measured counter-clockwise from theta = 0).
This script encloses, in rigorous interval arithmetic (mpmath.iv, outward rounding):
  * the curve length L,
  * each parameter theta_i with S(theta_i) = f_i L, where S is the arc length from 0,
  * each chord |x_i - x_j|,
and writes them as rational intervals for interval_verify.py.

Arc length. S(t) = int_0^t g, g = sqrt(r^2 + r'^2) > 0. Adaptive Simpson panels of width w
use the error bound w^5 M4 / 2880, where M4 encloses the maximum absolute fourth
derivative on that panel. The speed has period pi. The second half of the perimeter
uses the resulting enclosure for the first half.

Parameters. S is strictly increasing, so if S(t-) < f L < S(t+) for intervals evaluated
rigorously, then theta in [t-, t+].

Usage: python3 geom_bounds.py 7pt_empty   (writes certificate_7pt_empty_bounds.json; also 7pt, 10pt, 6pt_gap)
The six-point sample is named for the gap in its recovering set R = {2, 4, 5}.
"""
import json
import os
import sys
from fractions import Fraction as F

import mpmath as mp
import sympy as sp
from mpmath import iv

iv.dps = 40
mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = {
    "7pt": {"a": "0.4", "frac_ppm": [4844, 122298, 214496, 389557, 578681, 757500, 789044],
            "cycle_interval_witness": [
                {"k": [2], "vertices": [2, 3, 4, 5, 6], "edge": [3, 4],
                 "filling": [[2, 3, 5], [3, 4, 5], [2, 5, 6]]},
                {"k": [3, 4, 5, 6], "edge": [3, 4],
                 "filling": [[0, 1, 2], [0, 2, 6], [2, 5, 6], [2, 3, 5], [3, 4, 5]]},
            ],
            "expect": {"kclose": 3, "R": [3, 4, 5, 6],
                       "outcomes": {"EM_orig": ["failure", [2]], "ED_orig": ["failure", [2]],
                                    "EM_norm": ["success", [6]], "ED_norm": ["failure", [2]]}}},
    "10pt": {"a": "0.6", "frac_ppm": [0, 164505, 189813, 331883, 575031, 633687, 693281, 728317, 828480, 900962],
             "expect": {"kclose": 4, "R": [4], "offdiag_normalised": 3,
                       "outcomes": {"EM_orig": ["tie", [3, 4, 5]],
                                    "ED_orig": ["tie", list(range(2, 10))], "EM_norm": ["failure", [9]], "ED_norm": ["failure", [3]]}}},
    "7pt_empty": {"a": "0.4", "frac_ppm": [145296, 263138, 355397, 376999, 707582, 743002, 832032],
                  "cycle_interval_witness": [
                      {"k": [3], "edge": [0, 6],
                       "filling": [[0, 1, 2], [0, 1, 3], [0, 1, 6], [0, 2, 3], [1, 3, 4], [1, 4, 5], [1, 5, 6]]},
                      {"k": [4, 5, 6], "edge": [0, 1],
                       "filling": [[0, 1, 6], [1, 2, 3], [1, 3, 4], [1, 4, 5], [1, 5, 6]]},
                  ],
                  "expect": {"kclose": 3, "R": [3, 4, 5, 6],
                             "outcomes": {"EM_orig": ["failure", [2]], "ED_orig": ["tie", [2, 3, 4, 5, 6]],
                                          "EM_norm": ["failure", [2]]}}},
    "6pt_gap": {"a": "0.4", "frac_ppm": [207301, 356793, 685867, 736398, 778046, 835835],
                        "expect": {"kclose": 4, "R": [2, 4, 5]}},
}
N_SIMPSON = 6000
N_COVER = 3000
EPS = mp.mpf("1e-10")


def compile_iv(e, x):
    """Turn a sympy expression in x into a function evaluating it in interval arithmetic (exact constants)."""
    if e == x:
        return lambda t: t
    if e.is_Rational:
        c = iv.mpf(int(e.p)) / int(e.q)
        return lambda t: c
    if isinstance(e, sp.Add):
        fs = [compile_iv(a, x) for a in e.args]
        def f(t):
            r = fs[0](t)
            for g in fs[1:]:
                r = r + g(t)
            return r
        return f
    if isinstance(e, sp.Mul):
        fs = [compile_iv(a, x) for a in e.args]
        def f(t):
            r = fs[0](t)
            for g in fs[1:]:
                r = r * g(t)
            return r
        return f
    if isinstance(e, sp.Pow):
        b = compile_iv(e.base, x)
        q = e.exp
        assert q.is_Rational and q.q in (1, 2), q
        if q.q == 1:
            k = int(q.p)
            return (lambda t: b(t) ** k) if k > 0 else (lambda t: 1 / b(t) ** (-k))
        k = int(q.p)
        return (lambda t: iv.sqrt(b(t)) ** k) if k > 0 else (lambda t: 1 / iv.sqrt(b(t)) ** (-k))
    if isinstance(e, sp.cos):
        a = compile_iv(e.args[0], x); return lambda t: iv.cos(a(t))
    if isinstance(e, sp.sin):
        a = compile_iv(e.args[0], x); return lambda t: iv.sin(a(t))
    raise ValueError(f"unsupported node {e.func}")


def build(a_str):
    a_q = F(a_str)
    th = sp.symbols("th", real=True)
    a = sp.Rational(a_q.numerator, a_q.denominator)
    g = sp.sqrt((1 + a * sp.cos(2 * th)) ** 2 + (2 * a * sp.sin(2 * th)) ** 2)
    g4 = sp.diff(g, th, 4)
    gi = compile_iv(g, th)
    g4i = compile_iv(sp.simplify(g4), th)
    return a_q, gi, g4i


TOL = mp.mpf("1e-14")


def simpson_panel(gi, g4i, u, v):
    """Enclosure of int_u^v g for point endpoints u < v (mpf): Simpson plus the rigorous remainder
    w^5/2880 * max|g''''| on [u, v], with max|g''''| enclosed by interval evaluation on the panel."""
    U, V = iv.mpf(u), iv.mpf(v)
    W = V - U
    try:
        M4 = g4i(iv.mpf([u, v]))
    except (mp.libmp.libmpf.ComplexResult, ZeroDivisionError):
        return None, mp.inf  # enclosure too wide on this panel: caller splits it
    err = (W ** 5 / 2880) * max(abs(M4.a), abs(M4.b))
    return W / 6 * (gi(U) + 4 * gi((U + V) / 2) + gi(V)), err.b


def panel_table(gi, g4i, end):
    """Adaptive panels on [0, end]; each panel's remainder is at most TOL * width / end."""
    out, stack = [], [(mp.mpf(0), mp.mpf(end))]
    while stack:
        u, v = stack.pop()
        val, err = simpson_panel(gi, g4i, u, v)
        if err > TOL * (v - u) / end:
            m = (u + v) / 2
            stack += [(m, v), (u, m)]
            continue
        out.append((u, v, val + iv.mpf([-err, err])))
    out.sort(key=lambda p: p[0])
    return out


def S_point(gi, g4i, t, table):
    """Enclosure of int_0^t g for a point t in [0, end of table]."""
    total = iv.mpf(0)
    for u, v, val in table:
        if v <= t:
            total += val
        else:
            if u < t:
                pv, err = simpson_panel(gi, g4i, u, t)
                total += pv + iv.mpf([-err, err])
            break
    return total


class ArcLength:
    """S(t) = int_0^t g, enclosed rigorously for any point t in [0, 2 pi). g has period pi."""

    def __init__(self, gi, g4i):
        self.gi, self.g4i = gi, g4i
        self.pi_lo, self.pi_hi = iv.pi.a, iv.pi.b
        self.table = panel_table(gi, g4i, self.pi_lo)
        tail_hi = (iv.mpf(self.pi_hi) - self.pi_lo) * gi(iv.mpf([self.pi_lo, self.pi_hi]))
        base = sum((p[2] for p in self.table), iv.mpf(0))
        self.half = iv.mpf([base.a, base.b + tail_hi.b])  # int_0^pi g
        self.L = self.half * 2

    def S(self, t):
        t = mp.mpf(t)
        if t <= self.pi_lo:
            return S_point(self.gi, self.g4i, t, self.table)
        assert t >= self.pi_hi
        lo = S_point(self.gi, self.g4i, t - self.pi_hi, self.table)
        hi = S_point(self.gi, self.g4i, min(t - self.pi_lo, self.pi_lo), self.table)
        return iv.mpf([self.half.a + lo.a, self.half.b + hi.b])


def to_frac(x):
    m, e = mp.mpf(x).man_exp
    return F(int(m)) * (F(2) ** e) if e >= 0 else F(int(m), 2 ** (-e))


def main(name):
    cfg = SAMPLES[name]
    a_q, gi, g4i = build(cfg["a"])
    a = iv.mpf(cfg["a"])
    arc = ArcLength(gi, g4i)
    Lv = arc.L
    print(f"{name}: {len(arc.table)} panels, L in [{mp.nstr(Lv.a, 20)}, {mp.nstr(Lv.b, 20)}]")
    # float guesses for theta_i (non-rigorous; only used as centres of the brackets)
    a_mp = mp.mpf(cfg["a"])
    gm = lambda t: mp.sqrt((1 + a_mp * mp.cos(2 * t)) ** 2 + (2 * a_mp * mp.sin(2 * t)) ** 2)
    Lm = mp.quad(gm, mp.linspace(0, 2 * mp.pi, 33))
    thetas = []
    for f in cfg["frac_ppm"]:
        if f == 0:
            thetas.append(iv.mpf(0)); continue
        target = mp.mpf(f) / 10 ** 6 * Lm
        t = mp.findroot(lambda t: mp.quad(gm, mp.linspace(0, t, 17)) - target, 2 * mp.pi * mp.mpf(f) / 10 ** 6)
        tl, th_ = t - EPS, t + EPS
        fL = Lv * iv.mpf(F(f, 10 ** 6).numerator) / F(f, 10 ** 6).denominator
        Sl, Sh = arc.S(tl), arc.S(th_)
        assert Sl.b < fL.a and Sh.a > fL.b, f"bracket for f={f} not certified"
        thetas.append(iv.mpf([tl, th_]))
    X = [(( 1 + a * iv.cos(2 * t)) * iv.cos(t), (1 + a * iv.cos(2 * t)) * iv.sin(t)) for t in thetas]
    atoms = {}
    n = len(X)
    for i in range(n):
        for j in range(i + 1, n):
            c = iv.sqrt((X[i][0] - X[j][0]) ** 2 + (X[i][1] - X[j][1]) ** 2)
            atoms[f"c_{i}_{j}"] = [str(to_frac(c.a)), str(to_frac(c.b))]
    atoms["L"] = [str(to_frac(Lv.a)), str(to_frac(Lv.b))]
    width = max(float(F(b) - F(a_)) for a_, b in atoms.values())
    out = {"name": f"{name} peanut a={cfg['a']} (smooth curve, rigorous geometry bounds)", "n": n, "atoms": atoms,
           "reference": {"type": "arc", "frac": [f"{f}/1000000" for f in cfg["frac_ppm"]]},
           "expect": cfg["expect"],
           "provenance": {"panels": len(arc.table), "tol": str(TOL), "eps": str(EPS),
                          "max_width": width}}
    if "cycle_interval_witness" in cfg:
        out["cycle_interval_witness"] = cfg["cycle_interval_witness"]
    path = os.path.join(HERE, f"certificate_{name}_bounds.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}; largest interval width {width:.2e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "7pt")
