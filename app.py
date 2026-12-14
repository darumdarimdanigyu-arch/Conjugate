"""
Conjugate Beam Method Solver  -  Streamlit + Plotly + SymPy + NumPy
100 % offline: no CDN, no remote fonts/images, no external scripts.
Run:   streamlit run app.py
"""
import copy
import datetime
import html as _html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline as pyo
import streamlit as st
import sympy as sp

st.set_page_config(page_title="Conjugate Beam Solver", page_icon="📐", layout="wide")

def _stretch():
    try:
        v = tuple(int(p) for p in st.__version__.split(".")[:2])
    except Exception:
        v = (0, 0)
    return dict(width="stretch") if v >= (1, 50) else dict(use_container_width=True)


STRETCH = _stretch()
X = sp.Symbol("x")
S_ = sp.Symbol("s")
ZERO = sp.Integer(0)
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RMAP = {"Pin": 2, "Roller": 1, "Fixed": 3, "Guided": 2, "Internal Hinge": 0, "Free Overhang": 0}
TYPES = list(RMAP)
CODE = {"Pin": "pin", "Roller": "roller", "Fixed": "fixed", "Guided": "guided"}

# ----------------------------------------------------------------------------
# Units
# ----------------------------------------------------------------------------
UNITS = {
    "SI Metric (kN, m)": dict(L="m", F="kN", w="kN/m", M="kN·m", EI="kN·m²", E="GPa", I="mm⁴",
                              small="mm", big="m", f=1000.0, toEI=lambda E, I: E * I * 1e-6),
    "SI Small (N, mm)": dict(L="mm", F="N", w="N/mm", M="N·mm", EI="N·mm²", E="MPa", I="mm⁴",
                             small="mm", big="mm", f=1.0, toEI=lambda E, I: E * I),
    "US Customary (lb, ft)": dict(L="ft", F="lb", w="lb/ft", M="lb·ft", EI="lb·ft²", E="psi", I="in⁴",
                                  small="in", big="ft", f=12.0, toEI=lambda E, I: E * I / 144.0),
    "US Small (lb, in)": dict(L="in", F="lb", w="lb/in", M="lb·in", EI="lb·in²", E="psi", I="in⁴",
                              small="in", big="in", f=1.0, toEI=lambda E, I: E * I),
    "US Customary (kips, ft)": dict(L="ft", F="kips", w="kips/ft", M="kip·ft", EI="kip·ft²", E="ksi",
                                    I="in⁴", small="in", big="ft", f=12.0, toEI=lambda E, I: E * I / 144.0),
}
LENF = {"m": 1.0, "mm": 1e-3, "ft": 0.3048, "in": 0.0254}
FORCEF = {"kN": 1e3, "N": 1.0, "kips": 4448.2216, "lb": 4.4482216}
EPA = {"GPa": 1e9, "MPa": 1e6, "ksi": 6.894757e6, "psi": 6894.757}
IM4 = {"mm⁴": 1e-12, "in⁴": 4.162314e-7}


def R(v):
    return sp.Rational(str(round(float(v), 6)))


def pg(v, nd=5):
    v = float(v)
    if abs(v) < 1e-14:
        return "0"
    return f"{v:.{nd}g}"


def tn(v, nd=5):
    s = pg(v, nd)
    if "e" in s:
        m, e = s.split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    return s


def texu(u):
    return u.replace("·", "\\cdot ").replace("²", "^{2}").replace("³", "^{3}").replace("⁴", "^{4}")


def nice(e, nd=6):
    e = sp.sympify(e)
    rep = {}
    for n in e.atoms(sp.Number):
        if not n.is_Integer:
            rep[n] = sp.Float(float(f"{float(n):.{nd}g}"))
    return e.xreplace(rep) if rep else e


def tex(e):
    return sp.latex(nice(e))


# ----------------------------------------------------------------------------
# Beam data model (stored in st.session_state.beam)
# ----------------------------------------------------------------------------
def make_beam(unit="SI Metric (kN, m)"):
    return dict(unit=unit, L=10.0, tgt_x=5.0, symbolic=True, ei_mode="const", ei_input="direct", EI=20000.0,
                E=200.0, I=1e8, zones=[], sups=[], loads=[], nid=0, ver=0)


def nid(b):
    b["nid"] += 1
    return b["nid"]


def add_sup(b, tp, x):
    b["sups"].append(dict(id=nid(b), type=tp, x=float(x)))


def add_load(b, kind, **kw):
    d = dict(id=nid(b), kind=kind)
    d.update(kw)
    b["loads"].append(d)


def default_load(b, kind):
    L = b["L"]
    if kind == "Point Load":
        add_load(b, "P", P=10.0, x=round(L / 2, 3))
    elif kind == "UDL":
        add_load(b, "U", w=10.0, x1=0.0, x2=L)
    elif kind == "Triangular / Trapezoidal":
        add_load(b, "T", w1=0.0, w2=10.0, x1=0.0, x2=L)
    else:
        add_load(b, "M", M0=20.0, x=round(L / 2, 3))


def preset_beam(n):
    b = make_beam()
    if n == 1:
        b["L"] = 6.0; b["tgt_x"] = 3.0
        add_sup(b, "Pin", 0); add_sup(b, "Roller", 6)
        add_load(b, "U", w=10.0, x1=0.0, x2=6.0)
    elif n == 2:
        b["L"] = 10.0; b["tgt_x"] = 10.0
        add_sup(b, "Pin", 0); add_sup(b, "Roller", 7)
        add_load(b, "T", w1=0.0, w2=12.0, x1=0.0, x2=10.0)
    elif n == 3:
        b["L"] = 12.0; b["tgt_x"] = 9.0
        b["ei_mode"] = "stepped"
        b["zones"] = [dict(id=nid(b), x1=0.0, x2=6.0, m=2.0, m2=2.0), dict(id=nid(b), x1=6.0, x2=12.0, m=1.0, m2=1.0)]
        add_sup(b, "Fixed", 0); add_sup(b, "Internal Hinge", 6); add_sup(b, "Roller", 12)
        add_load(b, "T", w1=6.0, w2=12.0, x1=0.0, x2=12.0)
        add_load(b, "P", P=10.0, x=9.0)
    return b


def convert_beam(b, old, new):
    """Convert every stored number from unit system `old` to `new`."""
    uo, un = UNITS[old], UNITS[new]
    lf = LENF[uo["L"]] / LENF[un["L"]]
    ff = FORCEF[uo["F"]] / FORCEF[un["F"]]
    b["L"] *= lf
    b["tgt_x"] = b.get("tgt_x", 0.0) * lf
    for s in b["sups"]:
        s["x"] *= lf
    for z in b["zones"]:
        z["x1"] *= lf; z["x2"] *= lf
    for ld in b["loads"]:
        for k in ("x", "x1", "x2"):
            if k in ld:
                ld[k] *= lf
        for k in ("P",):
            if k in ld:
                ld[k] *= ff
        for k in ("w", "w1", "w2"):
            if k in ld:
                ld[k] *= ff / lf
        if "M0" in ld:
            ld["M0"] *= ff * lf
    b["EI"] *= ff * lf ** 2
    b["E"] *= EPA[uo["E"]] / EPA[un["E"]]
    b["I"] *= IM4[uo["I"]] / IM4[un["I"]]
    b["unit"] = new
    b["ver"] += 1


def effective_EI(b):
    U = UNITS[b["unit"]]
    return float(b["EI"]) if b["ei_input"] == "direct" else float(U["toEI"](b["E"], b["I"]))


def stations(b):
    """Distinct stations (x sorted) with sequential letters A, B, C ... and what sits there."""
    L = round(float(b["L"]), 6)
    U = UNITS[b["unit"]]
    ld_t, z_t, s_t = {}, {}, {}

    def put(d, x, t):
        x = round(min(max(float(x), 0.0), L), 6)
        d.setdefault(x, [])
        if t and t not in d[x]:
            d[x].append(t)

    put(ld_t, 0, ""); put(ld_t, L, "")
    for ld in b["loads"]:
        k = ld["kind"]
        if k == "P":
            put(ld_t, ld["x"], f"Point Load P = {pg(ld['P'])} {U['F']}")
        elif k == "M":
            put(ld_t, ld["x"], f"Point Moment M₀ = {pg(ld['M0'])} {U['M']}")
        elif ld["x2"] > ld["x1"]:
            nm = "UDL" if k == "U" else "Trapezoidal Load"
            put(ld_t, ld["x1"], f"{nm} Start"); put(ld_t, ld["x2"], f"{nm} End")
    if b["ei_mode"] != "const":
        for z in b["zones"]:
            if z["x2"] > z["x1"]:
                put(z_t, z["x1"], "EI Boundary"); put(z_t, z["x2"], "EI Boundary")
    nm_ = {"Pin": "Pin Support", "Roller": "Roller Support", "Fixed": "Fixed Support", "Guided": "Guided Support",
           "Internal Hinge": "Internal Hinge", "Free Overhang": "Free Overhang"}
    for sp_ in b["sups"]:
        put(s_t, sp_["x"], nm_[sp_["type"]])
    xs = sorted(set(ld_t) | set(z_t) | set(s_t))
    out = []
    for i, x in enumerate(xs):
        tags = ld_t.get(x, []) + z_t.get(x, []) + s_t.get(x, [])
        has_sup = any(t in ("Pin Support", "Roller Support", "Fixed Support", "Guided Support") for t in tags)
        if (x == 0 or abs(x - L) < 1e-9) and not has_sup:
            tags.append("Free End")
        out.append(dict(x=x, lab=LABELS[i] if i < 26 else f"S{i + 1}", what=" / ".join(tags) or "Station"))
    return out


def lab_of(sts, xv):
    xv = round(float(xv), 6)
    for s_ in sts:
        if abs(s_["x"] - xv) < 1e-6:
            return s_["lab"]
    return None


def labelled(b):
    sts = stations(b)
    items = sorted(copy.deepcopy(b["sups"]), key=lambda s: (s["x"], s["id"]))
    for s_ in items:
        s_["lab"] = lab_of(sts, s_["x"]) or "?"
    return items


# ----------------------------------------------------------------------------
# Determinacy / stability
# ----------------------------------------------------------------------------
def analyze(b):
    items = labelled(b)
    L = b["L"]
    r = sum(RMAP[s["type"]] for s in items)
    c = sum(1 for s in items if s["type"] == "Internal Hinge")
    eq = 3 + c
    issues, checks = [], []
    xs = [round(s["x"], 6) for s in items]
    dup = sorted({v for v in xs if xs.count(v) > 1})
    checks.append((not dup, "No two supports/hinges at the same location"
                   + (f"  (duplicates at x = {', '.join(pg(v) for v in dup)})" if dup else "")))
    bad_ends = [s["lab"] for s in items if s["type"] in ("Fixed", "Guided")
                and 1e-9 < s["x"] < L - 1e-9]
    checks.append((not bad_ends, "Fixed / Guided supports are at a beam end"
                   + (f"  (Support {', '.join(bad_ends)} is interior – not supported by this solver)" if bad_ends else "")))
    bad_h = [s["lab"] for s in items if s["type"] == "Internal Hinge" and not (1e-9 < s["x"] < L - 1e-9)]
    checks.append((not bad_h, "Internal hinges lie strictly inside the beam"))
    hor = any(s["type"] in ("Pin", "Fixed", "Guided") for s in items)
    checks.append((hor, "At least one support restrains horizontal movement (Pin / Fixed / Guided)"))
    has_vert = sum(1 for s in items if RMAP[s["type"]] > 0) > 0
    checks.append((has_vert, "The beam has at least one support"))
    geom_ok = all(ok for ok, _ in checks)
    status = "ok"
    if r > eq:
        status = "indeterminate"
    elif r < eq:
        status = "unstable"
    elif not geom_ok:
        status = "unstable"
    else:
        try:  # singular statics matrix => mechanism
            sups, hinges = real_support_lists(items)
            solve_static(R(L), sups, hinges, [], ("R", "M"))
            checks.append((True, "Equilibrium equations are solvable (no mechanism)"))
        except Exception:
            checks.append((False, "Equilibrium equations are singular (the arrangement is a mechanism)"))
            status = "unstable"
    return dict(items=items, r=r, c=c, eq=eq, checks=checks, status=status)


def real_support_lists(items):
    sups = [(R(s["x"]), CODE[s["type"]], s["lab"]) for s in items if s["type"] in CODE]
    hinges = [R(s["x"]) for s in items if s["type"] == "Internal Hinge"]
    return sups, hinges


# ----------------------------------------------------------------------------
# Statics engine (exact, SymPy).  Convention: x to the right, loads/reactions
# vertical.  F = upward force, C = clockwise couple, W = downward distributed
# load polynomial.  V positive = left face up, M positive = sagging.
# ----------------------------------------------------------------------------
def antider_raw(expr, var):
    return sp.integrate(expr, var, meijerg=False)


def absify(e):
    return e.replace(sp.log, lambda a: sp.log(sp.Abs(a)))


def antider(expr, var):
    """Real antiderivative (log -> log|.| so tapered-EI integrals stay real)."""
    return absify(antider_raw(expr, var))


def defint(expr, var, lo, hi):
    F = antider(expr, var)
    return F.subs(var, hi) - F.subs(var, lo)


def dist_terms(a, b_, w):
    """One record per distributed load: (a, V_seg, M_seg, b, V_end, M_end)."""
    ws = w.subs(X, S_)
    Vs = -defint(ws, S_, a, X)
    Ms = -defint((X - S_) * ws, S_, a, X)
    W = defint(w, X, a, b_)
    Mo = defint(X * w, X, a, b_)
    return [(a, Vs, Ms, b_, -W, -(W * X - Mo))]


def terms_from(loads):
    T = []
    for ld in loads:
        k = ld[0]
        if k == "F":
            T.append((ld[1], ld[2], ld[2] * (X - ld[1])))
        elif k == "C":
            T.append((ld[1], ZERO, sp.sympify(ld[2])))
        elif k == "W":
            T += dist_terms(ld[1], ld[2], sp.sympify(ld[3]))
    return T


def _contrib(t, xv, idx):
    if len(t) > 3 and t[3] is not None and xv >= t[3]:
        return t[idx + 3]
    return t[idx]


def ev(T, xv, idx, incl=False):
    tot = ZERO
    for t in T:
        if (t[0] <= xv) if incl else (t[0] < xv):
            tot += _contrib(t, xv, idx).subs(X, xv)
    return tot


def merge(pw):
    out = []
    for p, q, e in pw:
        if out and sp.expand(out[-1][2] - e) == 0:
            out[-1] = (out[-1][0], q, out[-1][2])
        else:
            out.append((p, q, e))
    return out


def make_pw(T, idx, L, extra=(), merge_=True):
    bps = sorted({ZERO, L, *[t[0] for t in T if 0 <= t[0] <= L],
                  *[t[3] for t in T if len(t) > 3 and t[3] is not None and 0 <= t[3] <= L], *extra})
    out = []
    for p, q in zip(bps[:-1], bps[1:]):
        e = ZERO
        for t in T:
            if t[0] <= p:
                e += _contrib(t, p, idx)
        out.append((p, q, sp.expand(e)))
    return merge(out) if merge_ else out


def solve_static(L, sups, hinges, loads, names, labfn=None, prime=""):
    lf = labfn or (lambda x: "")
    star = "'" if prime else ""
    unk, reac = [], []
    for (xs, tp, lb) in sups:
        if tp in ("pin", "roller", "fixed"):
            s = sp.Symbol(f"{names[0]}_{{{lb}}}"); unk.append(s); reac.append(("F", xs, s))
        if tp in ("fixed", "guided"):
            s = sp.Symbol(f"{names[1]}_{{{lb}}}"); unk.append(s); reac.append(("C", xs, s))
    T = terms_from(list(loads) + reac)
    eqs = [(f"\\sum F{star}_y = 0", ev(T, L, 1, True)),
           (f"\\sum M{star}_{{{lf(L)}{prime}}} = 0", ev(T, L, 2, True))]
    for xh in hinges:
        eqs.append((f"\\sum M{star}_{{{lf(xh)}{prime},\\,\\mathrm{{left}}}} = 0", ev(T, xh, 2, False)))
    if len(eqs) != len(unk):
        raise ValueError("not statically determinate")
    A, bv = sp.linear_eq_to_matrix([e for _, e in eqs], unk)
    if A.det() == 0:
        raise ValueError("singular")
    solv = dict(zip(unk, list(A.LUsolve(bv))))
    Ts = [tuple(v.subs(solv) if (i in (1, 2, 4, 5) and hasattr(v, "subs")) else v for i, v in enumerate(t)) for t in T]
    return dict(unk=unk, sol=solv, eqs=eqs, T=Ts, reac=reac)


def conj_setup(L, real_items, labfn):
    """Real supports -> conjugate supports: (list of (x, code, label), hinges)."""
    sups, hinges = [], []
    have0 = haveL = False
    for s in real_items:
        xs, tp, lb = R(s["x"]), s["type"], s["lab"]
        end = xs == 0 or xs == L
        if tp == "Free Overhang":
            continue
        if tp == "Internal Hinge":
            sups.append((xs, "roller", lb)); continue
        if xs == 0: have0 = True
        if xs == L: haveL = True
        if tp in ("Pin", "Roller"):
            if end: sups.append((xs, "roller", lb))
            else: hinges.append(xs)
        elif tp == "Guided":
            sups.append((xs, "guided", lb))
    if not have0:
        sups.append((ZERO, "fixed", labfn(0.0)))
    if not haveL:
        sups.append((L, "fixed", labfn(float(L))))
    sups.sort(key=lambda t: t[0])
    return sups, hinges


def conj_table(sts, items, L):
    rows = []
    for s_ in sts:
        x = s_["x"]
        here = [i for i in items if abs(i["x"] - x) < 1e-6]
        end = x < 1e-9 or abs(x - L) < 1e-9
        real, conj, why = [], [], []
        for i in here:
            t = i["type"]
            if t in ("Pin", "Roller"):
                if end:
                    real.append(f"{t} support"); conj.append(f"{t} support"); why.append("Δ = 0 and slope allowed → M′ = 0, V′ develops")
                else:
                    real.append(f"Interior {t.lower()}"); conj.append("Internal hinge"); why.append("Δ = 0 but slope continuous → M′ = 0, V′ continuous")
            elif t == "Fixed":
                real.append("Fixed support"); conj.append("Free end"); why.append("θ = 0 and Δ = 0 → V′ = 0 and M′ = 0")
            elif t == "Guided":
                real.append("Guided support"); conj.append("Guided support"); why.append("θ = 0, Δ allowed → V′ = 0, M′ develops")
            elif t == "Internal Hinge":
                real.append("Internal hinge"); conj.append("Interior roller support"); why.append("slope jumps, Δ continuous → V′ jumps, M′ continuous")
        if not here and end:
            real.append("Free end"); conj.append("Fixed support"); why.append("slope and Δ allowed → V′ and M′ develop")
        rows.append({"Station": f"{s_['lab']} → {s_['lab']}′", "x": pg(x),
                     "Real beam": " + ".join(real) or "no support", "Conjugate beam": " + ".join(conj) or "no support",
                     "Why": "; ".join(why) or "—"})
    return rows


def ei_intervals(b, L):
    """[(p, q, k)] where k is a SymPy number (stepped) or a linear expression in x (tapered)."""
    if b["ei_mode"] == "const" or not b["zones"]:
        return [(ZERO, L, sp.Integer(1))]
    tap = b["ei_mode"] == "tapered"
    zs = []
    for z in b["zones"]:
        if z["x2"] > z["x1"]:
            x1, x2 = R(z["x1"]), R(z["x2"])
            k1 = R(z["m"]); k2 = R(z.get("m2", z["m"])) if tap else k1
            ke = k1 if k1 == k2 else sp.together(k1 + (k2 - k1) * (X - x1) / (x2 - x1))
            zs.append((max(ZERO, x1), min(L, x2), ke))
    bps = sorted({ZERO, L, *[v for z in zs for v in (z[0], z[1])]})
    out = []
    for p, q in zip(bps[:-1], bps[1:]):
        k = sp.Integer(1)
        mid = (p + q) / 2
        for z in zs:
            if z[0] <= mid <= z[1]:
                k = z[2]
        out.append((p, q, sp.sympify(k)))
    return out


def mult_at(eis, xv):
    for p, q, m in eis:
        if p <= xv <= q:
            return m
    return eis[-1][2]


def real_loads(b, L):
    out, cnt = [], dict(P=0, U=0, T=0, M=0)
    for ld in b["loads"]:
        k = ld["kind"]; cnt[k] += 1; n = cnt[k]
        if k == "P":
            out.append(("F", R(ld["x"]), -R(ld["P"]), f"P_{n}"))
        elif k == "M":
            out.append(("C", R(ld["x"]), R(ld["M0"]), f"M0_{n}"))
        else:
            a, c = R(ld["x1"]), R(ld["x2"])
            if c <= a:
                continue
            if k == "U":
                w = sp.sympify(R(ld["w"]))
            else:
                w1, w2 = R(ld["w1"]), R(ld["w2"])
                w = sp.expand(w1 + (w2 - w1) * (X - a) / (c - a))
            out.append(("W", a, c, w, ("UDL " if k == "U" else "Trap. load ") + str(n)))
    return out


# ---------------- moment diagram by parts (reference support) ----------------
def moment_parts(loads_full, xref):
    parts = []

    def add(label, s0, n, c, lo, hi):
        if hi > lo and c != 0:
            parts.append(dict(label=label, s0=s0, n=n, c=c, lo=lo, hi=hi, left=(s0 <= lo)))

    for ld in loads_full:
        k, lab = ld[0], ld[-1]
        if k == "F":
            s, F = ld[1], ld[2]
            if s < xref: add(lab, s, 1, F, s, xref)
            elif s > xref: add(lab, s, 1, F, xref, s)
        elif k == "C":
            s, M0 = ld[1], ld[2]
            if s < xref: add(lab, s, 0, M0, s, xref)
            elif s > xref: add(lab, s, 0, -M0, xref, s)
        else:
            a, c, w = ld[1], ld[2], sp.sympify(ld[3])
            kk = sp.diff(w, X)
            if a < xref:                      # part left of reference
                a1, b1 = a, min(c, xref)
                wa, wb = w.subs(X, a1), w.subs(X, b1)
                add(lab + " (from a)", a1, 2, -wa / 2, a1, xref)
                add(lab + " (from a)", a1, 3, -kk / 6, a1, xref)
                if b1 < xref:
                    add(lab + " (ext. removal)", b1, 2, wb / 2, b1, xref)
                    add(lab + " (ext. removal)", b1, 3, kk / 6, b1, xref)
            if c > xref:                      # part right of reference
                a2, b2 = max(a, xref), c
                wa, wb = w.subs(X, a2), w.subs(X, b2)
                add(lab + " (from b)", b2, 2, -wb / 2, xref, b2)
                add(lab + " (from b)", b2, 3, kk / 6, xref, b2)
                if a2 > xref:
                    add(lab + " (ext. removal)", a2, 2, wa / 2, xref, a2)
                    add(lab + " (ext. removal)", a2, 3, -kk / 6, xref, a2)
    return parts


def part_expr(p):
    base = (X - p["s0"]) if p["left"] else (p["s0"] - X)
    return p["c"] * base ** p["n"]


# ----------------------------------------------------------------------------
# Numerics helpers
# ----------------------------------------------------------------------------
def pw_curve(pw, npts=60):
    xs, ys = [], []
    for p, q, e in pw:
        f = sp.lambdify(X, e, "numpy")
        t = np.linspace(float(p), float(q), npts)
        xs.append(t); ys.append(np.asarray(f(t), dtype=float) * np.ones_like(t))
    return np.concatenate(xs), np.concatenate(ys)


def pw_at(pw, xv, side="R"):
    xv = float(xv)
    for k, (p, q, e) in enumerate(pw):
        pf, qf = float(p), float(q)
        if side == "R" and (pf <= xv < qf or (k == len(pw) - 1 and xv <= qf)):
            return float(e.subs(X, sp.nsimplify(xv, rational=True)) if e.free_symbols else e)
        if side == "L" and ((pf < xv <= qf) or (k == 0 and xv <= pf)):
            return float(e.subs(X, sp.nsimplify(xv, rational=True)) if e.free_symbols else e)
    return float(pw[-1][2].subs(X, sp.nsimplify(xv, rational=True)))


def pw_extrema(pw):
    pts = []
    for p, q, e in pw:
        cand = [float(p), float(q)]
        try:
            d = sp.diff(e, X)
            if d != 0:
                co = [float(c) for c in sp.Poly(d, X).all_coeffs()]
                for rt in np.roots(co) if len(co) > 1 else []:
                    if abs(rt.imag) < 1e-9 and float(p) < rt.real < float(q):
                        cand.append(float(rt.real))
        except Exception:
            t = np.linspace(float(p), float(q), 401)
            y = np.asarray(sp.lambdify(X, e, "numpy")(t), dtype=float) * np.ones_like(t)
            cand += [float(t[np.argmax(y)]), float(t[np.argmin(y)])]
        for cx in cand:
            pts.append((cx, float(e.subs(X, sp.nsimplify(cx, rational=True)))))
    return max(pts, key=lambda t: t[1]), min(pts, key=lambda t: t[1])


def pw_tex(name, pw, sym, unit_tex="", sts=None):
    rows = []
    for p, q, e in pw:
        body = tex(e)
        if sym:
            body = r"\frac{1}{EI}\left(" + body + r"\right)"
        seg = ""
        if sts:
            la, lb = lab_of(sts, float(p)), lab_of(sts, float(q))
            if la and lb:
                seg = f"\\ \\ (\\mathrm{{{la}{lb}}})"
        rows.append(f"{body} & {tn(float(p))}\\le x\\le {tn(float(q))}{seg}")
    return name + "=\\begin{cases}" + r"\\ ".join(rows) + "\\end{cases}" + unit_tex


# ----------------------------------------------------------------------------
# The complete solution
# ----------------------------------------------------------------------------
def trunc(r, xc):
    """Portion of an elastic piece lying left of xc (cut through it if needed)."""
    if r["hi"] <= xc:
        return dict(r, cut=False)
    f = r["f"]
    A = defint(f, X, r["lo"], xc)
    Ax = defint(X * f, X, r["lo"], xc)
    xb = Ax / A if A != 0 else (r["lo"] + xc) / 2
    far = r["hi"] if r["left"] else r["lo"]
    return dict(r, hi=xc, A=A, xb=xb, cut=True, z=f.subs(X, xc), H=f.subs(X, far), far=far,
                bfull=abs(far - r["s0"]), bcut=abs(xc - r["s0"]), h2=f.subs(X, xc))


def _par(v):
    v = float(v)
    return f"({tn(v)})" if v < 0 else tn(v)


def _wrap(prefix, terms, suffix="", per=4):
    if not terms:
        return prefix + "0" + suffix
    groups = [" + ".join(terms[i:i + per]) for i in range(0, len(terms), per)]
    if len(groups) == 1:
        return prefix + groups[0] + suffix
    body = r"\begin{aligned}&" + prefix + groups[0]
    for g in groups[1:-1]:
        body += r"\\&\quad + " + g
    body += r"\\&\quad + " + groups[-1] + suffix + r"\end{aligned}"
    return body


def _solve_all(bj, xref_in, xt_in):
    b = json.loads(bj)
    U = UNITS[b["unit"]]
    sym = b["symbolic"]
    L = R(b["L"])
    Lf = float(L)
    EI0 = sp.Integer(1) if sym else R(effective_EI(b))
    sts = stations(b)
    sx = [R(s_["x"]) for s_ in sts]
    labat = lambda xv: lab_of(sts, xv) or "?"
    items = labelled(b)
    lu, fu = U["L"], U["F"]
    uL, uF, uM = texu(lu), texu(fu), texu(U["M"])
    sups, hinges = real_support_lists(items)
    eis = ei_intervals(b, L)
    steps = [[], [], [], [], []]
    out = {}
    xt = R(xt_in)
    tlab = lab_of(sts, float(xt)) or "T"
    sfx = "/EI" if sym else ""
    # symbolic (constant-EI) unit strings: slope ~ [F·L²]/EI, displacement ~ [F·L³]/EI
    th_u, de_u = f"{fu}·{lu}²", f"{fu}·{lu}³"
    de_us = f"{fu}·{lu}²·{U['small']}"
    tht = f" [{th_u}]/EI" if sym else ""
    det = f" [{de_u}]/EI" if sym else ""
    tht_l = r"\,\frac{\mathrm{" + texu(th_u) + r"}}{EI}" if sym else ""
    det_l = r"\,\frac{\mathrm{" + texu(de_u) + r"}}{EI}" if sym else ""
    ZL = labat(Lf)

    # =================== STEP 1 : real reactions ===================
    s1 = steps[0]
    rl = real_loads(b, L)
    rs = solve_static(L, sups, hinges, rl, ("R", "M"), labat)
    s1.append(("p", "Stations (detected automatically, left to right):"))
    s1.append(("tbl", pd.DataFrame([{"Station": s_["lab"], f"x ({lu})": pg(s_["x"]), "What is there": s_["what"]} for s_ in sts])))
    s1.append(("fig", ("Real beam – free-body diagram", fig_real(b, rs, items, sts))))
    s1.append(("p", "Sign convention: downward loads positive, upward reactions positive, clockwise couples positive; "
                    "positive M = sagging. Equilibrium equations of the real beam:"))
    for d, e in rs["eqs"]:
        s1.append(("tex", d + r":\quad " + tex(e) + " = 0"))
    for s_ in rs["unk"]:
        unit = uF if s_.name.startswith("R") else uM
        s1.append(("tex", sp.latex(s_) + " = " + tn(float(rs["sol"][s_])) + r"\,\mathrm{" + unit + "}"))
    Vr = make_pw(rs["T"], 1, L, sx, False)
    Mr = make_pw(rs["T"], 2, L, sx, False)

    # =================== STEP 2 : conjugate supports ===================
    s2 = steps[1]
    csups, chinges = conj_setup(L, items, labat)
    s2.append(("p", "Support transformation principle: if the real support allows a slope (θ ≠ 0), the conjugate support "
                    "develops a shear (V′ = θ); if the real support allows a displacement (Δ ≠ 0), the conjugate support "
                    "develops a moment (M′ = Δ). A support that allows neither (pin/roller: Δ = 0 but θ free) keeps "
                    "M′ = 0 but can carry shear V′; a fixed support (θ = Δ = 0) becomes a free end, and a free end becomes fixed."))
    s2.append(("tbl", pd.DataFrame(conj_table(sts, items, Lf))))
    s2.append(("fig", ("Conjugate beam supports", fig_conj_supports(Lf, csups, chinges, sts, U))))

    # =================== STEP 3 : moment by parts at a single reference ===================
    s3 = steps[2]
    xref = R(xref_in)
    rlab = labat(float(xref))
    loads_full = list(rl)
    for k, xx, s_ in rs["reac"]:
        loads_full.append((k, xx, rs["sol"][s_], s_.name))
    parts = moment_parts(loads_full, xref)
    s3.append(("p", f"Reference point: station {rlab} (x = {pg(float(xref))} {lu}). Instead of splitting the beam span by span, "
                    f"every force, reaction, distributed load and couple on the left of {rlab} is cantilevered toward {rlab}, "
                    f"and every one on the right of {rlab} is cantilevered toward {rlab} as well. This gives one unified moment diagram "
                    "by parts. Distributed loads are drawn as the extended load minus its extension; each part is cut at the EI "
                    "boundaries and divided by its EI multiplier."))
    recs, idx = [], 0
    for p in parts:
        f = part_expr(p)
        plabel = p["label"].replace("_{", "_").replace("}", "")
        for (ea, ec, m) in eis:
            lo, hi = max(p["lo"], ea), min(p["hi"], ec)
            if hi <= lo:
                continue
            idx += 1
            tap = m.has(X)
            fm = f / (m * EI0) if tap else sp.expand(f / (m * EI0))
            A = defint(fm, X, lo, hi)
            Ax = defint(X * fm, X, lo, hi)
            xb = Ax / A if A != 0 else (lo + hi) / 2
            near_zero = (lo == p["s0"]) if p["left"] else (hi == p["s0"])
            shape = {0: "rectangle", 1: "triangle", 2: "parabolic spandrel", 3: "cubic spandrel"}[p["n"]]
            if tap:
                shape, formula = "non-polynomial (tapered EI)", "A = ∫(M/EI)dx"
            else:
                if p["n"] > 0 and not near_zero:
                    shape = "truncated " + shape
                formula = "A = b·h" if p["n"] == 0 else (f"A = b·h/{p['n'] + 1}" if near_zero else f"A = (b₂h₂ − b₁h₁)/{p['n'] + 1}")
            recs.append(dict(idx=idx, label=plabel, lo=lo, hi=hi, f=fm, A=A, xb=xb, n=p["n"], s0=p["s0"], left=p["left"],
                             tap=tap, shape=shape, formula=formula, h1=fm.subs(X, lo), h2=fm.subs(X, hi), cut=False))
    rows = []
    for r in recs:
        la, lb = lab_of(sts, float(r["lo"])), lab_of(sts, float(r["hi"]))
        rows.append({"#": r["idx"], "Source": r["label"], "Shape": r["shape"], "n": r["n"],
                     "Span": f"{la or 'x'}–{lb or 'x'}", "b": pg(float(r["hi"] - r["lo"])),
                     "h (left)": pg(float(r["h1"])), "h (right)": pg(float(r["h2"])),
                     "Area A": pg(float(r["A"])), "x̄ (abs.)": pg(float(r["xb"])),
                     "x̄ from ref": pg(float(r["xb"] - xref)), "Formula": r["formula"]})
    s3.append(("fig", ("Moment diagram by parts (M/EI by parts)", fig_parts(Lf, recs, float(xref), sts, sym, U))))
    s3.append(("fig", ("Loaded conjugate beam", fig_conj(Lf, csups, chinges, recs, sts, sym, U))))
    s3.append(("h", "Moment by parts geometry table" + (" (ordinates are M/EI in units of 1/EI)" if sym else " (ordinates are M/EI)")))
    s3.append(("tbl", pd.DataFrame(rows)))
    sA = sum(float(r["A"]) for r in recs)
    s3.append(("tex", r"A_i=\frac{b_i h_i}{n_i+1},\qquad \sum A_i=" + tn(sA) + r"\qquad \sum A_i\bar{x}_i=" + tn(sum(float(r["A"] * r["xb"]) for r in recs))))
    s3.append(("p", "Positive area = upward elastic load on the conjugate beam (+M/EI); negative area = downward (−M/EI)."))

    # =================== STEP 4 : slope and displacement at the target ===================
    s4 = steps[3]
    elastic = [("W", r["lo"], r["hi"], -r["f"], "") for r in recs]
    cs = solve_static(L, csups, chinges, elastic, ("R'", "M'"), labat, "'")
    sol = cs["sol"]
    if sym:
        s4.append(("p", f"Symbolic mode: results are written as number × [load units · length units]/EI — slope θ and conjugate shear V′ in [{th_u}]/EI, displacement Δ and conjugate moment M′ in [{de_u}]/EI."))

    def cut_info(xc, incl):
        lr = [(k, xx, s_) for (k, xx, s_) in cs["reac"] if (xx < xc or (incl and xx <= xc))]
        pcs = [trunc(r, xc) for r in recs if r["lo"] < xc]
        return lr, pcs

    def ratio_lines(pcs, zname="z"):
        lines, k = [], 0
        for p in pcs:
            if not p["cut"] or p["n"] == 0:
                continue
            k += 1
            p["zname"] = f"{zname}_{{{k}}}"
            if p["tap"]:
                lines.append(f"{p['zname']}=\\frac{{M}}{{EI}}(x={tn(float(p['hi']))})={tn(float(p['z']))}\\quad\\text{{(tapered EI: evaluated directly)}}")
            else:
                n = p["n"]
                lines.append(f"\\frac{{H}}{{b_{{full}}^{{{n}}}}}=\\frac{{{p['zname']}}}{{b_{{cut}}^{{{n}}}}}\\ \\Rightarrow\\ "
                             f"{p['zname']}=H\\left(\\frac{{b_{{cut}}}}{{b_{{full}}}}\\right)^{{{n}}}="
                             f"{tn(float(p['H']))}\\left(\\frac{{{tn(float(p['bcut']))}}}{{{tn(float(p['bfull']))}}}\\right)^{{{n}}}={tn(float(p['z']))}"
                             f"\\quad(\\text{{part }}{p['idx']})")
        return lines

    s4.append(("h", "Part 1 — conjugate support reactions (equilibrium of the whole conjugate beam)"))
    s4.append(("p", "Using the areas A_i and centroids x̄_i from the Step 3 table (A_i acts at x̄_i; upward positive):"))
    fsyms = [sp.latex(s_) for k, xx, s_ in cs["reac"] if k == "F"]
    s4.append(("tex", r"\sum F'_y=0:\quad \sum R' + \sum A_i = 0"))
    s4.append(("tex", _wrap(r"\sum F'_y=0:\quad ", fsyms + [_par(r["A"]) for r in recs], " = 0")))
    s4.append(("tex", cs["eqs"][0][0] + r":\quad " + tex(cs["eqs"][0][1]) + " = 0"))
    m_terms = []
    for k, xx, s_ in cs["reac"]:
        m_terms.append(f"{sp.latex(s_)}({tn(float(L - xx))})" if k == "F" else sp.latex(s_))
    m_terms += [f"{_par(r['A'])}({tn(float(L - r['xb']))})" for r in recs]
    s4.append(("tex", rf"\sum M'_{{{ZL}'}}=0\ (\circlearrowright +):\quad \sum R'(L-x_j)+\sum M'+\sum A_i(L-\bar{{x}}_i)=0"))
    s4.append(("tex", _wrap(rf"\sum M'_{{{ZL}'}}=0:\quad ", m_terms, " = 0")))
    s4.append(("tex", cs["eqs"][1][0] + r":\quad " + tex(cs["eqs"][1][1]) + " = 0"))
    for xh, (dsc, ex) in zip(chinges, cs["eqs"][2:]):
        lr, pcs = cut_info(xh, False)
        for ln in ratio_lines(pcs, "z"):
            s4.append(("tex", ln))
        ht = []
        for k, xx, s_ in lr:
            ht.append(f"{sp.latex(s_)}({tn(float(xh - xx))})" if k == "F" else sp.latex(s_))
        ht += [f"{_par(p['A'])}({tn(float(xh - p['xb']))})" for p in pcs]
        s4.append(("tex", _wrap(dsc.split("=")[0] + r"=0:\quad ", ht, " = 0")))
        s4.append(("tex", dsc + r":\quad " + tex(ex) + " = 0"))
    for s_ in cs["unk"]:
        unit = ("" if sym else "")
        s4.append(("tex", sp.latex(s_) + " = " + tn(float(sol[s_])) + (tht_l if s_.name.startswith("R") else det_l)))

    # ---- Part 2 : cut at target
    s4.append(("h", f"Part 2 — section the conjugate beam at the target point {tlab}′ (x = {pg(float(xt))} {lu})"))
    incl0 = bool(xt == 0)
    lr, pcs = cut_info(xt, incl0)
    s4.append(("p", f"The conjugate beam is cut at x = {pg(float(xt))} {lu}. The free body on the left of the cut contains the "
                    "conjugate reactions to the left and the elastic-load parts to the left (truncated where the cut passes through them). "
                    "V′ and M′ are drawn in their positive directions, so V′ = θ and M′ = Δ."
                    + (" (At the left end the beam only exists to the right, so the end reaction is included.)" if incl0 else "")))
    rl_lines = ratio_lines(pcs, "z")
    if rl_lines:
        s4.append(("p", "The cut passes through some parts, so the cut ordinates z are found by ratio & proportion (similar triangles / similar parabolas):"))
        for ln in rl_lines:
            s4.append(("tex", ln))
    prow = []
    for p in pcs:
        prow.append({"#": p["idx"], "Part": p["label"], "n": p["n"], "Status": "cut (truncated)" if p["cut"] else "whole",
                     "b": pg(float(p["hi"] - p["lo"])), "h (left)": pg(float(p["h1"])), "h (right/cut)": pg(float(p["h2"])),
                     "Area A": pg(float(p["A"])), "x̄ (abs.)": pg(float(p["xb"]))})
    if prow:
        s4.append(("tbl", pd.DataFrame(prow)))
    Vp = sum((sol[s_] for k, xx, s_ in lr if k == "F"), ZERO) + sum((p["A"] for p in pcs), ZERO)
    Mp = sum((sol[s_] for k, xx, s_ in lr if k == "C"), ZERO) + sum((sol[s_] * (xt - xx) for k, xx, s_ in lr if k == "F"), ZERO) \
        + sum((p["A"] * (xt - p["xb"]) for p in pcs), ZERO)
    s4.append(("fig", ("Sectioned conjugate beam (free-body diagram)", fig_cut(float(xt), pcs, lr, sol, csups, sts, U, tlab, float(Vp), float(Mp), sym))))
    Rf = [(s_, xx) for k, xx, s_ in lr if k == "F"]
    Rc = [s_ for k, xx, s_ in lr if k == "C"]
    fs_sym = [sp.latex(s_) for s_, xx in Rf] + [f"A_{{{p['idx']}}}" for p in pcs]
    fs_num = [_par(sol[s_]) for s_, xx in Rf] + [_par(p["A"]) for p in pcs]
    s4.append(("tex", _wrap(r"\sum F_y=0:\quad ", fs_sym, r" - V' = 0")))
    s4.append(("tex", _wrap(r"\sum F_y=0:\quad ", fs_num, r" - V' = 0\ \Rightarrow\ V'=\theta_{" + tlab + "}=" + tn(float(Vp)) + tht_l)))
    ms_sym = [sp.latex(s_) for s_ in Rc] + [f"{sp.latex(s_)}(x_t-x_{{{labat(float(xx))}}})" for s_, xx in Rf] + \
             [f"A_{{{p['idx']}}}(x_t-\\bar{{x}}_{{{p['idx']}}})" for p in pcs]
    ms_num = [_par(sol[s_]) for s_ in Rc] + [f"{_par(sol[s_])}({tn(float(xt - xx))})" for s_, xx in Rf] + \
             [f"{_par(p['A'])}({tn(float(xt - p['xb']))})" for p in pcs]
    s4.append(("tex", _wrap(r"\sum M_{cut}=0\ (\circlearrowleft +):\quad M' - ", ms_sym, " = 0")))
    s4.append(("tex", _wrap(r"\sum M_{cut}=0:\quad M' - ", ms_num, r" = 0\ \Rightarrow\ M'=\Delta_{" + tlab + "}=" + tn(float(Mp)) + det_l)))

    # ---- check against exact piecewise integration
    Vc = make_pw(cs["T"], 1, L, sx, False)
    Mc = make_pw(cs["T"], 2, L, sx, False)
    th_chk = pw_at(Vc, float(xt), "R" if incl0 else "L")
    dl_chk = pw_at(Mc, float(xt), "R")
    (_a, _b), (_c, _d) = pw_extrema(Vc)
    (_e, _f), (_g, _h) = pw_extrema(Mc)
    tscale = max(abs(_b), abs(_d), 1e-300)
    dscale = max(abs(_f), abs(_h), 1e-300)
    ok = abs(float(Vp) - th_chk) <= 1e-9 * tscale and abs(float(Mp) - dl_chk) <= 1e-9 * dscale

    th, dl = float(Vp), float(Mp)
    th = 0.0 if abs(th) < 1e-6 * tscale else th
    dl = 0.0 if abs(dl) < 1e-6 * dscale else dl
    fS = U["f"]
    th_dir = "counterclockwise ↺" if th > 1e-15 else ("clockwise ↻" if th < -1e-15 else "zero")
    dl_dir = "upward ↑" if dl > 1e-15 else ("downward ↓" if dl < -1e-15 else "zero")
    deg = th * 180 / np.pi
    s4.append(("h", "Final answer"))
    s4.append(("ans", f"θ_{tlab} = {pg(th)}{tht} rad  ({pg(deg)}{tht} °)  {th_dir}"))
    if sym:
        dtxt = f"Δ_{tlab} = {pg(dl)}{det}"
        if U["small"] != U["big"]:
            dtxt += f"  ( = {pg(dl * fS)} [{de_us}]/EI )"
    else:
        dtxt = f"Δ_{tlab} = {pg(dl * fS)} {U['small']}"
        if U["small"] != U["big"]:
            dtxt += f"  ( {pg(dl)} {U['big']} )"
    s4.append(("ans", dtxt + f"  {dl_dir}"))
    if not incl0:
        rr = [(s_, xx) for k, xx, s_ in cs["reac"] if k == "F" and xx == xt and 0 < xt < L]
        if rr:
            th_r = th + float(sol[rr[0][0]])
            s4.append(("p", f"At a real internal hinge the slope jumps: θ({tlab}⁻) = {pg(th)}{tht} rad, θ({tlab}⁺) = {pg(th_r)}{tht} rad."))
    s4.append(("p", ("✓ Checked against exact piecewise integration of M/EI — identical." if ok else
                     "⚠ The cut result differs from the piecewise integration check; please report this beam.")))
    out["answer"] = dict(theta=th, delta=dl, tlab=tlab)

    # =================== SECTION 5 : exact piecewise integration of M/EI ===================
    s5 = steps[4]
    nseg = len(Mr)
    seg_name = lambda p, q: f"{labat(float(p))}{labat(float(q))}"
    names = [seg_name(p, q) for (p, q, _) in Mr]
    C1 = [sp.Symbol(f"C_{{1,{nm}}}") for nm in names]
    C2 = [sp.Symbol(f"C_{{2,{nm}}}") for nm in names]
    wrapx = (lambda e: r"\frac{1}{EI}\left(" + tex(e) + r"\right)") if sym else tex
    s5.append(("p", "The real beam is divided into the segments between consecutive stations. On each segment: "
                    "θ(x) = V′(x) = ∫ M/EI dx + C₁  and  Δ(x) = M′(x) = ∬ M/EI dx dx + C₁x + C₂. "
                    "The constants of every segment are found from the support (boundary) and continuity conditions."
                    + (" In symbolic mode all expressions and constants are multiples of 1/EI." if sym else "")))
    fk, thk, dek = [], [], []
    for k, (p, q, Me) in enumerate(Mr):
        mk = mult_at(eis, (p + q) / 2)
        f = Me / (mk * EI0) if mk.has(X) else sp.expand(Me / (mk * EI0))
        Th_raw = antider_raw(f, X)
        Th = absify(Th_raw)
        D1 = absify(antider_raw(Th_raw, X))
        th_k = Th + C1[k]
        de_k = D1 + C1[k] * X + C2[k]
        fk.append(f); thk.append(th_k); dek.append(de_k)
        rng = f"{tn(float(p))}\\le x\\le {tn(float(q))}"
        s5.append(("h", f"Segment {names[k]}  ({pg(float(p))} ≤ x ≤ {pg(float(q))} {lu})"))
        s5.append(("tex", f"M_{{{names[k]}}}(x)={tex(Me)}\\ \\mathrm{{{uM}}}"))
        s5.append(("tex", r"\frac{M}{EI}=" + (wrapx(f) if True else "") + (r"\ \ (\text{EI multiplier } k=" + tex(mk) + ")" if mk != 1 else "")))
        s5.append(("tex", f"\\theta_{{{names[k]}}}(x)=\\int\\frac{{M}}{{EI}}dx+C_1={wrapx(th_k)}"))
        s5.append(("tex", f"\\Delta_{{{names[k]}}}(x)=\\iint\\frac{{M}}{{EI}}dx\\,dx+C_1x+C_2={wrapx(de_k)}"))
    unk = C1 + C2

    def seg_at(xv, prefer_left=True):
        for k, (p, q, _) in enumerate(Mr):
            if (p < xv < q) or (prefer_left and xv == q) or ((not prefer_left) and xv == p):
                return k
        return 0 if xv == 0 else nseg - 1

    cond, cdesc = [], []
    for k in range(nseg - 1):
        xs_ = Mr[k][1]
        la = labat(float(xs_))
        cond.append(dek[k].subs(X, xs_) - dek[k + 1].subs(X, xs_))
        cdesc.append(f"\\Delta_{{{names[k]}}}({tn(float(xs_))})=\\Delta_{{{names[k + 1]}}}({tn(float(xs_))})\\quad(\\text{{continuity at }}{la})")
        if xs_ not in hinges:
            cond.append(thk[k].subs(X, xs_) - thk[k + 1].subs(X, xs_))
            cdesc.append(f"\\theta_{{{names[k]}}}({tn(float(xs_))})=\\theta_{{{names[k + 1]}}}({tn(float(xs_))})\\quad(\\text{{continuity at }}{la})")
    for (xs_, code, lb) in sups:
        k = seg_at(xs_, True)
        if code in ("pin", "roller", "fixed"):
            cond.append(dek[k].subs(X, xs_)); cdesc.append(f"\\Delta_{{{names[k]}}}({tn(float(xs_))})=0\\quad(\\text{{support }}{lb})")
        if code in ("fixed", "guided"):
            cond.append(thk[k].subs(X, xs_)); cdesc.append(f"\\theta_{{{names[k]}}}({tn(float(xs_))})=0\\quad(\\text{{support }}{lb})")
    s5.append(("h", "Boundary and continuity conditions"))
    s5.append(("p", f"Unknown constants: {2 * nseg}.  Conditions: {len(cond)}  (displacement continuity at every station, slope continuity except at "
                    "internal hinges, Δ = 0 at pins/rollers/fixed ends, θ = 0 at fixed/guided ends)."))
    for ex, ds in zip(cond, cdesc):
        s5.append(("tex", ds + r":\quad " + tex(ex) + " = 0"))
    A_, b_ = sp.linear_eq_to_matrix(cond, unk)
    csol = dict(zip(unk, list(A_.LUsolve(b_))))
    for u_ in unk:
        s5.append(("tex", sp.latex(u_) + " = " + tn(float(csol[u_])) + (tht_l if u_ in C1 else det_l)))
    thP = [(p, q, sp.expand(thk[k].subs(csol))) for k, (p, q, _) in enumerate(Mr)]
    deP = [(p, q, sp.expand(dek[k].subs(csol))) for k, (p, q, _) in enumerate(Mr)]
    s5.append(("h", "Final slope and displacement equations"))
    s5.append(("tex", pw_tex(r"\theta(x)", thP, sym, r"\ \mathrm{rad}", sts)))
    s5.append(("tex", pw_tex(r"\Delta(x)", deP, sym, r"\ \mathrm{" + texu(lu) + "}", sts)))
    kt = seg_at(xt, not incl0)
    th_i = float(thP[kt][2].subs(X, xt))
    dl_i = float(deP[kt][2].subs(X, xt))
    s5.append(("h", f"Evaluate at the target point {tlab} (x = {pg(float(xt))} {lu}, segment {names[kt]})"))
    s5.append(("tex", f"\\theta_{{{tlab}}}=\\theta_{{{names[kt]}}}({tn(float(xt))})={tn(th_i)}{tht_l}\\ \\mathrm{{rad}}"))
    s5.append(("tex", f"\\Delta_{{{tlab}}}=\\Delta_{{{names[kt]}}}({tn(float(xt))})={tn(dl_i)}{det_l}" + (f"={tn(dl_i * fS)}\\,\\frac{{\\mathrm{{{texu(de_us)}}}}}{{EI}}" if sym else f"\\ \\mathrm{{{texu(lu)}}}={tn(dl_i * fS)}\\ \\mathrm{{{texu(U['small'])}}}")))
    ok2 = abs(th_i - float(Vp)) <= 1e-9 * tscale and abs(dl_i - float(Mp)) <= 1e-9 * dscale
    s5.append(("p", ("✓ Same numerical θ and Δ as the Moment Diagram by Parts method (Section 4)." if ok2 else
                     "⚠ This result differs from Section 4; please report this beam.")))
    out["ok"] = ok and ok2
    figs_theta = fig_curve(thP, Lf, "Slope θ(x) — exact piecewise integration", (f"θ·EI ({th_u})" if sym else "θ (rad)"), "#d62728", sts)
    figs_delta = fig_curve(deP, Lf, "Displacement Δ(x) — exact piecewise integration", (f"Δ·EI ({de_u})" if sym else f"Δ ({lu})"), "#1f77b4", sts)
    s5.append(("fig", ("Slope θ(x)", figs_theta)))
    s5.append(("fig", ("Displacement Δ(x)", figs_delta)))


    # ---- optional full curves & tables
    figs = dict()
    figs["theta"], figs["delta"] = figs_theta, figs_delta
    trow = []
    for s_ in sts:
        xv = s_["x"]
        thu = f" [{th_u}]/EI" if sym else " rad"
        dlu = f" [{de_us}]/EI" if sym else f" [{U['small']}]"
        trow.append({"Station": s_["lab"], f"x ({lu})": pg(xv), f"θ (x⁻){thu}": pg(pw_at(thP, xv, "L")),
                     f"θ (x⁺){thu}": pg(pw_at(thP, xv, "R")),
                     f"Δ{dlu}": pg(pw_at(deP, xv, "R") * fS)})
    out["station_table"] = pd.DataFrame(trow)
    s5.append(("h", "Slope and displacement at every station"))
    s5.append(("tbl", out["station_table"]))

    # ---- V & M
    (xm1, vm1), (xm2, vm2) = pw_extrema(Mr)
    (xv1, vv1), (xv2, vv2) = pw_extrema(Vr)

    def at(xx):
        lb = lab_of(sts, xx)
        return f"{lb}" if lb else f"x={tn(xx)}"
    vm_blocks = [("h", "Real shear force and bending moment (segments between stations)"),
                 ("tex", pw_tex("V(x)", Vr, False, r"\ \mathrm{" + uF + "}", sts)),
                 ("tex", pw_tex("M(x)", Mr, False, r"\ \mathrm{" + uM + "}", sts)),
                 ("tex", r"V_{max}=" + tn(vv1) + r"\ (\text{at }" + at(xv1) + r"),\quad V_{min}=" + tn(vv2) + r"\ (\text{at }" + at(xv2) + ")"),
                 ("tex", r"M_{max}=" + tn(vm1) + r"\ (\text{at }" + at(xm1) + r"),\quad M_{min}=" + tn(vm2) + r"\ (\text{at }" + at(xm2) + ")")]
    figs["V"] = fig_curve(Vr, Lf, "Real shear force V(x)", f"V ({fu})", "#2ca02c", sts, extrema=((xv1, vv1), (xv2, vv2)))
    figs["M"] = fig_curve(Mr, Lf, "Real bending moment M(x)", f"M ({U['M']})", "#9467bd", sts, extrema=((xm1, vm1), (xm2, vm2)))
    out.update(dict(steps=steps, vm_blocks=vm_blocks, figs=figs, Vc=Vc, Mc=Mc, Vr=Vr, Mr=Mr, sym=sym,
                    reactions={s_.name: float(v) for s_, v in rs["sol"].items()},
                    cons={s_.name: float(v) for s_, v in sol.items()}, recs=recs, tlab=tlab))
    return out


solve_all = st.cache_data(show_spinner="Solving…", max_entries=24)(_solve_all)


# ----------------------------------------------------------------------------
# Graphics
# ----------------------------------------------------------------------------
BLUE, RED, GREEN, GREY = "#1f77b4", "#d62728", "#2ca02c", "#555"





def arrow(fig, x, y_tail, y_head, color, text=None, textpos=None):
    fig.add_annotation(x=x, y=y_head, ax=x, ay=y_tail, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.6, arrowcolor=color, text="")
    if text:
        fig.add_annotation(x=x, y=textpos if textpos is not None else y_tail, text=text, showarrow=False,
                           font=dict(color=color, size=11), yshift=10 if (textpos is None and y_tail > y_head) else 0)


def add_support(fig, xs, code, H, L, y0=0.0, side=None):
    d = L * 0.012
    mk = lambda y, **m: fig.add_trace(go.Scatter(x=[xs], y=[y0 + y], mode="markers", marker=m, hoverinfo="skip"))
    if code == "pin":
        mk(-0.12 * H, symbol="triangle-up", size=17, color="#ddd", line=dict(color="#333", width=1.5))
    elif code == "roller":
        mk(-0.12 * H, symbol="triangle-up", size=15, color="#ddd", line=dict(color="#333", width=1.5))
        mk(-0.3 * H, symbol="circle-open", size=8, color="#333", line=dict(width=1.5))
    elif code in ("fixed", "guided"):
        fig.add_shape(type="line", x0=xs, x1=xs, y0=y0 - 0.55 * H, y1=y0 + 0.55 * H, line=dict(color="#333", width=3))
        sgn = side if side is not None else (-1 if xs <= L / 2 else 1)
        for yy in np.linspace(-0.5 * H, 0.5 * H, 7):
            fig.add_shape(type="line", x0=xs, x1=xs + sgn * 2.2 * d, y0=y0 + yy, y1=y0 + yy + 0.12 * H, line=dict(color="#333", width=1))
        if code == "guided":
            for yy in (-0.3 * H, 0.3 * H):
                fig.add_trace(go.Scatter(x=[xs - sgn * 1.3 * d], y=[y0 + yy], mode="markers", marker=dict(symbol="circle-open", size=7, color="#333"), hoverinfo="skip"))
    elif code == "hinge":
        mk(0, symbol="circle", size=12, color="white", line=dict(color="#333", width=2))
    elif code == "free":
        mk(-0.1 * H, symbol="x", size=9, color="#999")


def base_layout(fig, L, h=330, title=None, ytitle=None, hide_y=True, xunit="m"):
    pad = max(L * 0.06, 1e-6)
    fig.update_layout(height=h, margin=dict(l=70, r=30, t=75, b=45),
                      title=dict(text=title, x=0.01, y=0.98, yanchor="top", font=dict(size=14)) if title else None,
                      plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
                      font=dict(family="Arial, Helvetica, sans-serif", size=12),
                      xaxis=dict(range=[-pad, L + pad], title=f"x ({xunit})" if xunit else None, zeroline=False, gridcolor="#eee"),
                      yaxis=dict(title=ytitle, showgrid=not hide_y, zeroline=False, gridcolor="#eee",
                                 showticklabels=not hide_y, fixedrange=False))
    return fig


def add_stations(fig, sts, prime=False, xmax=None):
    for s_ in sts:
        if xmax is not None and s_["x"] > xmax + 1e-9:
            continue
        fig.add_shape(type="line", xref="x", yref="paper", x0=s_["x"], x1=s_["x"], y0=0, y1=1,
                      line=dict(color="#cfd6e4", width=1, dash="dot"), layer="below")
        fig.add_annotation(x=s_["x"], y=1, xref="x", yref="paper", yanchor="bottom",
                           text=f"<b>{s_['lab']}{'′' if prime else ''}</b>", showarrow=False,
                           font=dict(size=14, color="#1a3c6e"), hovertext=s_["what"])


def draw_beam_base(fig, b, items, H, U, sts, show_dims=True):
    L = b["L"]
    for p, q, m in ei_intervals(b, R(L)):
        pf, qf = float(p), float(q)
        if m.has(X):
            k1, k2 = float(m.subs(X, p)), float(m.subs(X, q))
            t1, t2 = 0.035 * H * abs(k1) ** 0.8, 0.035 * H * abs(k2) ** 0.8
            fig.add_trace(go.Scatter(x=[pf, qf, qf, pf], y=[t1, t2, -t2, -t1], mode="lines", fill="toself", fillcolor="#2b3a55",
                                     line=dict(color="#2b3a55", width=1), hoverinfo="skip"))
            fig.add_annotation(x=(pf + qf) / 2, y=0.2 * H, text=f"{pg(k1)}EI → {pg(k2)}EI", showarrow=False, font=dict(size=11, color="#2b3a55"), yshift=8)
        else:
            kf = float(m)
            fig.add_trace(go.Scatter(x=[pf, qf], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=6 * kf ** 0.6), hoverinfo="skip"))
            if kf != 1:
                fig.add_annotation(x=(pf + qf) / 2, y=0.2 * H, text=f"{pg(kf)}EI", showarrow=False, font=dict(size=11, color="#2b3a55"), yshift=8)
    for x_, code, lab in real_support_marks(items):
        add_support(fig, x_, code, H, L)
    add_stations(fig, sts)
    if show_dims:
        yd = -1.2 * H
        for s1, s2 in zip(sts[:-1], sts[1:]):
            a, c = s1["x"], s2["x"]
            if c - a < 1e-9:
                continue
            fig.add_annotation(x=c, y=yd, ax=a, ay=yd, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, startarrowhead=2, arrowwidth=1, arrowcolor="#888", text="")
            fig.add_annotation(x=(a + c) / 2, y=yd, text=f"{s1['lab']}{s2['lab']} = {pg(c - a)} {U['L']}", showarrow=False, yshift=9, font=dict(size=10, color="#666"))


def beam_fig(b, items=None, h=340, target=None):
    U = UNITS[b["unit"]]
    items = items or labelled(b)
    sts = stations(b)
    L = b["L"]
    H = L * 0.1
    fig = go.Figure()
    draw_beam_base(fig, b, items, H, U, sts)
    draw_loads(fig, b, H, U)
    if target is not None:
        tl = lab_of(sts, target) or "T"
        fig.add_trace(go.Scatter(x=[target], y=[0], mode="markers", marker=dict(symbol="star", size=20, color="#ff7f0e", line=dict(color="#333", width=1)),
                                 hovertemplate=f"Target point {tl}: x = {pg(target)} {U['L']}<extra></extra>"))
        fig.add_annotation(x=target, y=0.0, text=f"<b>Target {tl}</b><br>θ, Δ", showarrow=True, arrowhead=0, ax=0, ay=-62,
                           font=dict(size=11, color="#ff7f0e"), bgcolor="rgba(255,255,255,0.85)")
    base_layout(fig, L, h, xunit=U["L"])
    fig.update_yaxes(range=[-1.7 * H, 1.9 * H])
    return fig


def fig_real(b, rs, items, sts):
    U = UNITS[b["unit"]]
    L = b["L"]
    H = L * 0.1
    fig = go.Figure()
    draw_beam_base(fig, b, items, H, U, sts, show_dims=False)
    draw_loads(fig, b, H, U)
    for k, xx, s_ in rs["reac"]:
        v = float(rs["sol"][s_])
        nm = s_.name.replace("_{", "<sub>").replace("}", "</sub>")
        if k == "F" and abs(v) > 1e-12:
            sg = 1 if v > 0 else -1
            arrow(fig, float(xx), -1.0 * H * sg, -0.14 * H * sg, GREEN, f"{nm} = {pg(v)} {U['F']}", -1.15 * H * sg)
        elif k == "C" and abs(v) > 1e-12:
            fig.add_annotation(x=float(xx), y=-0.8 * H, text=f"{'↻' if v > 0 else '↺'} {nm} = {pg(abs(v))} {U['M']}", showarrow=False, font=dict(color=GREEN, size=11))
    base_layout(fig, L, 320, title="Real beam — loads and reactions (FBD)", xunit=U["L"])
    fig.update_yaxes(range=[-1.7 * H, 1.9 * H])
    return fig


def fig_conj_supports(L, csups, chinges, sts, U):
    H = L * 0.1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=6), hoverinfo="skip"))
    for (xs, code, lab) in csups:
        add_support(fig, float(xs), code, H, L)
    for xh in chinges:
        add_support(fig, float(xh), "hinge", H, L)
    add_stations(fig, sts, prime=True)
    base_layout(fig, L, 230, title="Conjugate beam — transformed supports (before applying the elastic load)", xunit=U["L"])
    fig.update_yaxes(range=[-1.2 * H, 1.2 * H])
    return fig


PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def _curve(f, lo, hi, n=50):
    t = np.linspace(lo, hi, n)
    y = np.asarray(sp.lambdify(X, f, "numpy")(t), dtype=float) * np.ones_like(t)
    return t, y


def fig_conj(L, csups, chinges, recs, sts, sym, U):
    fig = go.Figure()
    curves = [(_curve(r["f"], float(r["lo"]), float(r["hi"])), i) for i, r in enumerate(recs)]
    H = max([np.abs(y).max() for (t, y), i in curves] + [1e-12])
    for (t, y), i in curves:
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[y, np.zeros_like(t)], mode="lines", fill="toself",
                                 fillcolor=col, opacity=0.35, line=dict(color=col, width=1.2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=5), hoverinfo="skip"))
    for (xs, code, lab) in csups:
        add_support(fig, float(xs), code, H, L)
    for xh in chinges:
        add_support(fig, float(xh), "hinge", H, L)
    add_stations(fig, sts, prime=True)
    base_layout(fig, L, 340, title="Conjugate beam loaded with M/EI by parts (+ upward, − downward)" + (" — ordinates in units of 1/EI" if sym else ""), xunit=U["L"])
    fig.update_yaxes(showticklabels=True, showgrid=True, title="M/EI", range=[-1.6 * H, 1.6 * H], tickformat=".3g")
    return fig


def fig_parts(L, recs, xref, sts, sym, U):
    fig = go.Figure()
    H = max([abs(float(r["h1"])) for r in recs] + [abs(float(r["h2"])) for r in recs] + [1e-12])
    for i, r in enumerate(recs):
        t, y = _curve(r["f"], float(r["lo"]), float(r["hi"]))
        col = "#1f77b4" if float(r["A"]) >= 0 else "#d62728"
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[y, np.zeros_like(t)], mode="lines", fill="toself", fillcolor=col, opacity=0.25,
                                 line=dict(color=col, width=1.3), name=r["label"],
                                 hovertemplate=f"#{r['idx']} {r['label']}<br>{r['shape']} (n={r['n']})<br>A={pg(float(r['A']))}, x̄={pg(float(r['xb']))}<extra></extra>"))
        ym = y[np.argmax(np.abs(y))]
        peak = pg(max([float(r['h1']), float(r['h2'])], key=abs), 3)
        fig.add_annotation(x=float(r["xb"]), y=ym * (0.55 if r["n"] else 0.5),
                           text=f"#{r['idx']} n={r['n']}<br>h={peak}, b={pg(float(r['hi'] - r['lo']), 3)}<br>A={pg(float(r['A']), 3)}, x̄={pg(float(r['xb']), 3)}",
                           showarrow=False, font=dict(size=9, color=col), bgcolor="rgba(255,255,255,0.75)")
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=4), hoverinfo="skip"))
    fig.add_vline(x=xref, line_dash="dash", line_color="#ff7f0e")
    add_stations(fig, sts)
    base_layout(fig, L, 400, title="Moment diagram by parts (M/EI) — single reference point (dashed)" + (" — ordinates are M, divide by EI" if sym else ""), xunit=U["L"])
    fig.update_yaxes(showticklabels=True, showgrid=True, range=[-1.5 * H, 1.5 * H], tickformat=".3g", title="M/EI")
    return fig


def fig_cut(xt, pcs, left_reac, sol, csups, sts, U, tlab, vp, mp, sym):
    fig = go.Figure()
    curves = [(_curve(p["f"], float(p["lo"]), float(p["hi"])), i) for i, p in enumerate(pcs)]
    H = max([np.abs(y).max() for (t, y), i in curves] + [1e-12])
    for (t, y), i in curves:
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[y, np.zeros_like(t)], mode="lines", fill="toself",
                                 fillcolor=col, opacity=0.35, line=dict(color=col, width=1.2), hoverinfo="skip"))
        p = pcs[i]
        fig.add_annotation(x=float(p["xb"]), y=y[np.argmax(np.abs(y))] * 0.5, text=f"A<sub>{p['idx']}</sub>", showarrow=False, font=dict(size=10, color=col))
    fig.add_trace(go.Scatter(x=[0, xt], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=5), hoverinfo="skip"))
    for (xs, code, lab) in csups:
        if float(xs) <= xt + 1e-9:
            add_support(fig, float(xs), code, H, max(xt, 1e-9))
    for k, xx, s_ in left_reac:
        v = float(sol[s_])
        nm = s_.name.replace("_{", "<sub>").replace("}", "</sub>").replace("'", "′")
        if k == "F" and abs(v) > 1e-15:
            sg = 1 if v > 0 else -1
            arrow(fig, float(xx), -1.0 * H * sg, -0.12 * H * sg, GREEN, f"{nm} = {pg(v, 3)}", -1.12 * H * sg)
    arrow(fig, xt, 0.05 * H, -1.0 * H, "#d62728", "V′", -1.12 * H)
    fig.add_annotation(x=xt, y=1.15 * H, text="M′ ↺", showarrow=False, font=dict(size=14, color="#d62728"))
    fig.add_vline(x=xt, line_dash="dash", line_color="#ff7f0e")
    add_stations(fig, sts, prime=True, xmax=xt)
    base_layout(fig, xt, 330, title=f"Sectioned conjugate beam at target {tlab}′ (x = {pg(xt)} {U['L']}) — positive V′ and M′ shown", xunit=U["L"])
    fig.update_xaxes(range=[-0.08 * xt - 1e-9, xt * 1.08 + 1e-9])
    fig.update_yaxes(showticklabels=False, range=[-1.8 * H, 1.8 * H])
    return fig


def fig_curve(pw, L, title, ytitle, color, sts, extrema=None):
    t, y = pw_curve(pw, 80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=color, width=2.5), fill="tozeroy",
                             fillcolor=color + "22", hovertemplate="x=%{x:.4g}<br>y=%{y:.5g}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=2), hoverinfo="skip"))
    add_stations(fig, sts)
    if extrema:
        for (xx, vv) in extrema:
            lb = lab_of(sts, xx)
            fig.add_annotation(x=xx, y=vv, text=f"{pg(vv)}" + (f" @ {lb}" if lb else f" @ x={pg(xx)}"), showarrow=True, arrowhead=2,
                               ax=0, ay=-30 if vv >= 0 else 30, font=dict(size=11, color=color))
    base_layout(fig, L, 300, title=title, ytitle=ytitle, hide_y=False, xunit="")
    ymin, ymax = float(np.min(y)), float(np.max(y))
    span = max(ymax - ymin, 1e-12)
    fig.update_yaxes(range=[min(ymin, 0) - 0.25 * span, max(ymax, 0) + 0.25 * span], tickformat=".3g")
    return fig


def conversion_chart():
    """Real -> conjugate support chart (drawn locally, no images)."""
    rows = [("Hinged Support", "pin", "end", "Hinged Support", "pin", "end"),
            ("Roller Support", "roller", "end", "Roller Support", "roller", "end"),
            ("Fixed Support", "fixed", "end", "Free End", None, "end"),
            ("Free End", None, "end", "Fixed Support", "fixed", "end"),
            ("Interior Support", "pin", "mid", "Internal Hinge", "hinge", "mid"),
            ("Internal Hinge", "hinge", "mid", "Interior Support", "pin", "mid")]
    fig = go.Figure()
    n = len(rows)
    H, hb = 0.8, 1.4
    for i, (ln, lc, lp, rn, rc, rp) in enumerate(rows):
        y = n - i - 0.45
        for cx, name, code, pos in ((2.6, ln, lc, lp), (7.6, rn, rc, rp)):
            x0, x1 = (cx - hb, cx + hb)
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y, y], mode="lines", line=dict(color="#555", width=9), hoverinfo="skip"))
            xs = x0 if pos == "end" else cx
            if code:
                add_support(fig, xs, code, H, 10, y0=y, side=-1)
            fig.add_annotation(x=cx, y=y + 0.38, text=name, showarrow=False, font=dict(size=13))
        fig.add_shape(type="line", x0=0, x1=10, y0=n - i - 1, y1=n - i - 1, line=dict(color="#ccc", width=1))
    fig.add_annotation(x=2.6, y=n + 0.25, text="<b>Real Beam Support</b>", showarrow=False, font=dict(size=15))
    fig.add_annotation(x=7.6, y=n + 0.25, text="<b>Conjugate Beam Support</b>", showarrow=False, font=dict(size=15))
    fig.update_layout(height=70 * n + 70, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=False, xaxis=dict(range=[0, 10], visible=False, fixedrange=True),
                      yaxis=dict(range=[-0.1, n + 0.6], visible=False, fixedrange=True))
    return fig


def real_support_marks(items):
    cd = {"Pin": "pin", "Roller": "roller", "Fixed": "fixed", "Guided": "guided", "Internal Hinge": "hinge", "Free Overhang": "free"}
    return [(s["x"], cd[s["type"]], s["lab"]) for s in items]





def draw_loads(fig, b, H, U):
    L = b["L"]
    ws = [abs(v) for ld in b["loads"] for v in ([ld["w"]] if ld["kind"] == "U" else [ld["w1"], ld["w2"]] if ld["kind"] == "T" else [])]
    wmax = max(ws + [1e-12])
    for ld in b["loads"]:
        k = ld["kind"]
        if k == "P":
            sgn = 1 if ld["P"] >= 0 else -1
            arrow(fig, ld["x"], sgn * 1.25 * H, 0.04 * H * sgn, RED, f"{pg(ld['P'])} {U['F']}", sgn * 1.25 * H)
        elif k in ("U", "T"):
            a, c = ld["x1"], ld["x2"]
            if c <= a:
                continue
            w1, w2 = (ld["w"], ld["w"]) if k == "U" else (ld["w1"], ld["w2"])
            h1, h2 = 1.0 * H * w1 / wmax, 1.0 * H * w2 / wmax
            fig.add_trace(go.Scatter(x=[a, a, c, c], y=[0, h1, h2, 0], mode="lines", fill="toself", fillcolor="rgba(214,39,40,0.18)",
                                     line=dict(color=RED, width=1.2), hoverinfo="skip"))
            n = max(2, int((c - a) / L * 14))
            for t in np.linspace(a, c, n + 1):
                hh = h1 + (h2 - h1) * (t - a) / (c - a)
                if abs(hh) > 0.05 * H:
                    arrow(fig, t, hh, 0.03 * H * np.sign(hh), RED)
            lab = f"w = {pg(w1)} {U['w']}" if k == "U" else f"{pg(w1)} → {pg(w2)} {U['w']}"
            fig.add_annotation(x=(a + c) / 2, y=max(h1, h2, 0) + 0.02 * H, text=lab, showarrow=False, yshift=10, font=dict(size=11, color=RED))
        else:
            fig.add_trace(go.Scatter(x=[ld["x"]], y=[0.55 * H], mode="text", text=["↻" if ld["M0"] >= 0 else "↺"], textfont=dict(size=26, color="#ff7f0e"), hoverinfo="skip"))
            fig.add_annotation(x=ld["x"], y=0.55 * H, text=f"{pg(abs(ld['M0']))} {U['M']}", showarrow=False, yshift=24, font=dict(size=11, color="#ff7f0e"))



















# ----------------------------------------------------------------------------
# Report export (self-contained, inline CSS, no CDN)
# ----------------------------------------------------------------------------
STEP_TITLES = ["Section 1 — Solve Forces / Reactions on the Real Beam",
               "Section 2 — Draw the Conjugate Beam & Its Supports",
               "Section 3 — Moment Diagram by Parts (Single Chosen Reference Point)",
               "Section 4 — Solve Slope (θ) & Displacement (Δ) at the Target Point",
               "Section 5 — Alternative Process of Solution: Exact Piecewise Integration of M/EI"]


def _html_items(items, parts):
    for it in items:
        kind, c = it
        if kind == "h":
            parts.append(f"<h4>{_html.escape(c)}</h4>")
        elif kind == "p":
            parts.append(f"<p>{_html.escape(c)}</p>")
        elif kind == "ans":
            parts.append(f"<p class='ans'>{_html.escape(c)}</p>")
        elif kind == "tex":
            parts.append(f"<div class='tex'>{_html.escape(c)}</div>")
        elif kind == "fig":
            parts.append(f"<h4>{_html.escape(c[0])}</h4>" + c[1].to_html(full_html=False, include_plotlyjs=False, config=dict(displaylogo=False)))
        else:
            parts.append(c.to_html(index=False, border=0))


def build_html(steps, extra, title, banner=""):
    css = ("body{font-family:Arial,Helvetica,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}"
           "h1{color:#1a3c6e}h3{color:#1a3c6e;border-bottom:2px solid #dde;padding-bottom:4px;margin-top:30px}h4{color:#334;margin:18px 0 6px}"
           ".tex{background:#f5f7fb;border-left:4px solid #1a3c6e;padding:8px 12px;font-family:Consolas,monospace;"
           "white-space:pre-wrap;overflow-x:auto;font-size:13px;margin:4px 0}table{border-collapse:collapse;font-size:13px;margin:8px 0}"
           "td,th{border:1px solid #ccd;padding:4px 8px}th{background:#eef}.note{color:#666;font-size:12px}"
           ".ans{background:#e8f6ec;border:1px solid #9fd3ad;padding:8px 12px;font-weight:bold;border-radius:6px}")
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_html.escape(title)}</title><style>{css}</style>"
             f"<script>{pyo.get_plotlyjs()}</script></head><body><h1>{_html.escape(title)}</h1>"
             f"<p class='note'>Generated {datetime.datetime.now():%Y-%m-%d %H:%M} – fully offline report. "
             f"Equations are shown as LaTeX source. {_html.escape(banner)}</p>"]
    for ttl, items in zip(STEP_TITLES, steps):
        parts.append(f"<h3>{_html.escape(ttl)}</h3>")
        _html_items(items, parts)
    _html_items(extra, parts)
    parts.append("</body></html>")
    return "".join(parts)


def build_txt(steps, extra, title, banner=""):
    out = [title, "=" * len(title), banner, ""]
    for ttl, items in list(zip(STEP_TITLES, steps)) + [("Additional results", extra)]:
        out += ["", ttl, "-" * len(ttl)]
        for kind, c in items:
            if kind == "fig":
                out.append(f"[figure: {c[0]}]")
            elif kind == "tbl":
                out.append(c.to_string(index=False))
            else:
                out.append(c)
    return "\n".join(out)


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def badge(n, text):
    st.markdown(
        f"<div style='display:inline-block;background:#1a3c6e;color:white;padding:4px 14px;border-radius:16px;"
        f"font-weight:600;font-size:14px;margin-bottom:6px'>Step {n} of 3 — {text}</div>", unsafe_allow_html=True)


def card(html_inner, color="#f3f6fb"):
    st.markdown(f"<div style='background:{color};border:1px solid #dde3ee;border-radius:10px;padding:14px 18px;margin:8px 0'>{html_inner}</div>",
                unsafe_allow_html=True)


def goto(name):
    st.session_state.screen = name


def hint(t):
    st.caption("💡 " + t)


def render_blocks(blocks):
    for kind, c in blocks:
        if kind == "h":
            st.markdown("##### " + c)
        elif kind == "p":
            st.markdown(c)
        elif kind == "ans":
            st.success(c)
        elif kind == "tex":
            st.latex(c)
        elif kind == "fig":
            st.plotly_chart(c[1], key="pc_" + c[0], **STRETCH)
        else:
            st.dataframe(c, hide_index=True, **STRETCH)


def target_selector(b, key):
    """Pick any station or a custom x. Updates b['tgt_x']."""
    U = UNITS[b["unit"]]
    L = float(b["L"])
    ver = b["ver"]
    sts = stations(b)
    opts = {f"Point {s_['lab']} — {s_['what']} (x = {s_['x']:.2f} {U['L']})": s_["x"] for s_ in sts}
    custom = "Custom distance x…"
    labels = list(opts) + [custom]
    b["tgt_x"] = float(min(max(b.get("tgt_x", 0.0), 0.0), L))
    cur = next((k for k, v in opts.items() if abs(v - b["tgt_x"]) < 1e-6), custom)
    pick = st.selectbox("Select Target Point to Solve for Slope (θ) & Displacement (Δ):", labels, index=labels.index(cur), key=f"tgtsel_{key}_{ver}")
    if pick == custom:
        kx = f"tgtx_{key}_{ver}"
        clamp_key(kx, 0, L)
        b["tgt_x"] = float(st.number_input(f"Custom target distance x ({U['L']})", 0.0, L, float(min(max(b["tgt_x"], 0.0), L)), key=kx, format="%g"))
    else:
        b["tgt_x"] = float(opts[pick])


def load_preset(n):
    cur = st.session_state.beam
    nb = preset_beam(n)
    if cur["unit"] != nb["unit"]:
        convert_beam(nb, nb["unit"], cur["unit"])
    nb["symbolic"] = cur["symbolic"]
    nb["ver"] = cur["ver"] + 1
    nb["unit"] = cur["unit"]
    st.session_state.beam = nb
    st.session_state.unit_sel = nb["unit"]


def reset_beam():
    old = st.session_state.get("beam")
    b = make_beam()
    b["ver"] = (old["ver"] + 1) if old else 0
    st.session_state.beam = b
    st.session_state.unit_sel = b["unit"]
    for k in ("ref_sel", "show_vm", "show_all", "show_all_prev", "exp_ver"):
        st.session_state.pop(k, None)
    st.session_state.screen = "draw"


def _sync(src, dst):
    st.session_state[dst] = st.session_state[src]


def delete_item(key, id_):
    b = st.session_state.beam
    b[key] = [x for x in b[key] if x["id"] != id_]


def clamp_key(k, lo, hi):
    if k in st.session_state:
        try:
            v = float(st.session_state[k])
            nv = float(min(max(v, lo), hi))
            if nv != v:
                st.session_state[k] = nv
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Screens
# ----------------------------------------------------------------------------
def welcome():
    st.title("👋 Hello & Welcome to the Conjugate Beam Solver")
    card("Welcome! This app solves the <b>slope</b> and <b>displacement</b> of statically determinate beams with the "
         "Conjugate Beam Method — one clear step at a time, with diagrams and full equations.")
    st.button("Next →", type="primary", on_click=goto, args=("definition",), **STRETCH)


def definition():
    st.button("← Back", on_click=goto, args=("welcome",))
    st.title("What is the Conjugate Beam Method?")
    card("The <b>Conjugate Beam Method</b> replaces the real beam with a fictitious <i>conjugate beam</i> of the same length, "
         "with transformed supports, and loads it with the real beam's <b>M/EI diagram</b>. Then the conjugate "
         "<b>shear V′</b> equals the real <b>slope θ</b>, and the conjugate <b>bending moment M′</b> equals the real "
         "<b>displacement Δ</b> — so a calculus problem becomes simple statics.")
    st.markdown("**The two conjugate-beam theorems**")
    st.markdown("- **Theorem 1:** The slope at a point of the real beam equals the shear at the corresponding point of the conjugate beam.\n"
                "- **Theorem 2:** The displacement at a point of the real beam equals the bending moment at the corresponding point of the conjugate beam.")
    st.latex(r"\theta = V',\qquad \Delta = M'")
    st.markdown("#### Support conversion: real beam → conjugate beam")
    st.plotly_chart(conversion_chart(), key="conv_chart", **STRETCH)
    st.button("Next → Draw Your Beam", type="primary", on_click=goto, args=("draw",), **STRETCH)


def screen2():
    b = st.session_state.beam
    ver = b["ver"]
    U = UNITS[b["unit"]]
    badge(1, "Draw Your Beam")
    st.button("← Back to Definition", on_click=goto, args=("definition",))
    st.header("Draw Your Beam")
    ph = st.empty()
    ph2 = st.empty()

    # ---------------- units / stiffness
    st.subheader("1 · Units & length")
    pick_u = st.selectbox("Unit system", list(UNITS), index=list(UNITS).index(b["unit"]), key="unit_sel")
    if pick_u != b["unit"]:
        convert_beam(b, b["unit"], pick_u)
        st.rerun()
    hint(f"Lengths in {U['L']}, point loads in {U['F']}, distributed loads in {U['w']}, moments in {U['M']}. "
         "Switching units converts every value you already entered.")
    b["L"] = st.number_input(f"Beam length L ({U['L']})", min_value=0.001, value=float(b["L"]), key=f"L_{ver}", format="%g")
    L = b["L"]

    st.subheader("2 · Flexural rigidity (EI)")
    b["symbolic"] = st.checkbox("Symbolic EI mode — show answers in terms of 1/EI", value=b["symbolic"], key=f"sym_{ver}")
    modes = ["Constant EI", "Stepped / Piecewise EI", "Tapered / Linearly Varying EI"]
    cur_mode = {"const": 0, "stepped": 1, "tapered": 2}[b["ei_mode"]]
    # collapsed while Symbolic EI mode is on (label changes with the state so the expander re-mounts)
    with st.expander("EI along the beam" + ("\u200b" if b["symbolic"] else ""), expanded=not b["symbolic"]):
        mpick = st.radio("EI along the beam", modes, index=cur_mode, horizontal=True, key=f"eim_{ver}",
                         label_visibility="collapsed")
        if not b["symbolic"]:
            b["ei_input"] = "direct" if st.radio("EI input", ["Direct EI value", "Separate E and I"],
                                                 index=0 if b["ei_input"] == "direct" else 1, horizontal=True,
                                                 key=f"eii_{ver}").startswith("Direct") else "EI"
            if b["ei_input"] == "direct":
                b["EI"] = st.number_input(f"EI ({U['EI']})", min_value=1e-9, value=float(b["EI"]), key=f"EI_{ver}", format="%g")
            else:
                cc = st.columns(2)
                b["E"] = cc[0].number_input(f"E — modulus of elasticity ({U['E']})", min_value=1e-9, value=float(b["E"]), key=f"E_{ver}", format="%g")
                b["I"] = cc[1].number_input(f"I — moment of inertia ({U['I']})", min_value=1e-9, value=float(b["I"]), key=f"I_{ver}", format="%g")
                st.caption(f"EI = E·I = {pg(effective_EI(b))} {U['EI']}")
    b["ei_mode"] = ["const", "stepped", "tapered"][modes.index(mpick)]
    tapered = b["ei_mode"] == "tapered"
    if b["ei_mode"] != "const":
        if not b["zones"]:
            b["zones"].append(dict(id=nid(b), x1=0.0, x2=float(L), m=1.0, m2=1.0))
        st.caption("Each zone has stiffness k × EI (e.g. 2, 1.5, 0.5). Zones must be contiguous from 0 to L."
                   + (" In a tapered zone k varies linearly from k₁ at x₁ to k₂ at x₂." if tapered else ""))
        for z in list(b["zones"]):
            cc = st.columns([3, 3, 3, 3, 0.8] if tapered else [3, 3, 3, 0.8])
            kx1, kx2 = f"zx1_{z['id']}_{ver}", f"zx2_{z['id']}_{ver}"
            clamp_key(kx1, 0, L); clamp_key(kx2, 0, L)
            z["x1"] = cc[0].number_input(f"x₁ ({U['L']})", 0.0, float(L), float(min(z["x1"], L)), key=kx1, format="%g")
            z["x2"] = cc[1].number_input(f"x₂ ({U['L']})", 0.0, float(L), float(min(z["x2"], L)), key=kx2, format="%g")
            z["m"] = cc[2].number_input("k₁ (EI × k)" if tapered else "k (EI × k)", 0.01, 100.0, float(z["m"]), key=f"zm_{z['id']}_{ver}", format="%g")
            if tapered:
                z["m2"] = cc[3].number_input("k₂ (EI × k)", 0.01, 100.0, float(z.get("m2", z["m"])), key=f"zm2_{z['id']}_{ver}", format="%g")
            else:
                z["m2"] = z["m"]
            cc[-1].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
            cc[-1].button("🗑", key=f"zd_{z['id']}_{ver}", on_click=delete_item, args=("zones", z["id"]))
        zs = sorted((z["x1"], z["x2"]) for z in b["zones"])
        contiguous = bool(zs) and abs(zs[0][0]) < 1e-9 and abs(zs[-1][1] - L) < 1e-9 and all(abs(p[1] - q[0]) < 1e-9 for p, q in zip(zs[:-1], zs[1:]))
        if not contiguous:
            st.warning("Zones are not contiguous from 0 to L. Any uncovered length is treated as 1 × EI, and overlaps use the later zone.")
        if st.button("+ Add EI zone", key=f"zadd_{ver}"):
            last = max((z["x2"] for z in b["zones"]), default=0.0)
            b["zones"].append(dict(id=nid(b), x1=float(min(last, L)), x2=float(L), m=1.0, m2=1.0)); st.rerun()

    # ---------------- supports
    st.subheader("3 · Supports & reactions")
    hint("Pin r=2 · Roller r=1 · Fixed r=3 · Guided r=2 · Internal Hinge (condition c=1) · Free Overhang r=0. "
         "Move any support with the number box or the slider.")
    items = labelled(b)
    labmap = {s["id"]: s["lab"] for s in items}
    step_ = float(f"{max(L / 400, 1e-6):.2g}")
    for s in items:
        i_ = s["id"]
        real = next(x for x in b["sups"] if x["id"] == i_)
        kx, ks = f"sx_{i_}_{ver}", f"ss_{i_}_{ver}"
        clamp_key(kx, 0, L); clamp_key(ks, 0, L)
        cc = st.columns([0.9, 1.5, 1.3, 2.6, 0.7])
        cc[0].markdown(f"<br>**Support {labmap[i_]}**", unsafe_allow_html=True)
        real["type"] = cc[1].selectbox("Type", TYPES, index=TYPES.index(real["type"]), key=f"st_{i_}_{ver}")
        v0 = float(min(max(real["x"], 0), L))
        cc[2].number_input(f"x ({U['L']})", 0.0, float(L), v0, step=step_, key=kx, format="%g", on_change=_sync, args=(kx, ks))
        cc[3].slider("position", 0.0, float(L), v0, step=step_, key=ks, on_change=_sync, args=(ks, kx), label_visibility="collapsed")
        cc[4].button("🗑", key=f"sd_{i_}_{ver}", on_click=delete_item, args=("sups", i_))
        real["x"] = float(st.session_state[kx])
    ca = st.columns([2, 1, 3])
    new_t = ca[0].selectbox("New support type", TYPES, key=f"newst_{ver}")
    if ca[1].button("➕ Add support", key=f"addst_{ver}"):
        add_sup(b, new_t, 0.0 if not b["sups"] else float(L) / 2); st.rerun()

    # ---------------- loads
    st.subheader("4 · Loads")
    hint("Downward loads and clockwise moments are positive. Use a negative value for an upward load / counter-clockwise moment.")
    for ld in list(b["loads"]):
        i_ = ld["id"]; k = ld["kind"]
        name = dict(P="Point load", U="UDL", T="Trapezoidal / triangular", M="Point moment")[k]
        cc = st.columns([1.5, 1.2, 1.2, 1.2, 1.2, 0.7])
        cc[0].markdown(f"<br>**{name}**", unsafe_allow_html=True)
        def nin(col, lbl, key, mn=None, mx=None):
            kk = f"{key}_{i_}_{ver}"
            if mx is not None:
                clamp_key(kk, mn, mx)
                return col.number_input(lbl, mn, mx, float(min(max(ld[key], mn), mx)), key=kk, format="%g")
            return col.number_input(lbl, value=float(ld[key]), key=kk, format="%g")
        if k == "P":
            ld["P"] = nin(cc[1], f"P ({U['F']})", "P"); ld["x"] = nin(cc[2], f"x ({U['L']})", "x", 0.0, float(L))
        elif k == "M":
            ld["M0"] = nin(cc[1], f"M₀ ({U['M']})", "M0"); ld["x"] = nin(cc[2], f"x ({U['L']})", "x", 0.0, float(L))
        elif k == "U":
            ld["w"] = nin(cc[1], f"w ({U['w']})", "w"); ld["x1"] = nin(cc[2], f"x₁ ({U['L']})", "x1", 0.0, float(L)); ld["x2"] = nin(cc[3], f"x₂ ({U['L']})", "x2", 0.0, float(L))
        else:
            ld["w1"] = nin(cc[1], f"w₁ ({U['w']})", "w1"); ld["w2"] = nin(cc[2], f"w₂ ({U['w']})", "w2")
            ld["x1"] = nin(cc[3], f"x₁ ({U['L']})", "x1", 0.0, float(L)); ld["x2"] = nin(cc[4], f"x₂ ({U['L']})", "x2", 0.0, float(L))
        cc[5].button("🗑", key=f"ld_{i_}_{ver}", on_click=delete_item, args=("loads", i_))
    ca = st.columns([2, 1, 3])
    lk = ca[0].selectbox("New load type", ["Point Load", "UDL", "Triangular / Trapezoidal", "Point Moment"], key=f"newld_{ver}")
    if ca[1].button("➕ Add load", key=f"addld_{ver}"):
        default_load(b, lk); st.rerun()

    # ---------------- target point
    st.subheader("5 · Target point (slope & displacement)")
    hint("The star on the drawing marks where θ and Δ will be solved. Pick a station letter or type any distance along the beam.")
    target_selector(b, "s2")

    # ---------------- presets
    st.subheader("6 · Quick presets")
    pc = st.columns(3)
    for i, (col, name) in enumerate(zip(pc, ["Simply Supported UDL", "Overhanging + Triangular Load",
                                             "Stepped 2EI/EI + Hinge + Trapezoid"]), start=1):
        col.button(name, key=f"pre{i}", on_click=load_preset, args=(i,), **STRETCH)

    sts_ = stations(b)
    ph2.caption("Stations: " + "  ·  ".join(f"**{s_['lab']}** x={s_['x']:.2f}" for s_ in sts_))
    ph.plotly_chart(beam_fig(b, target=b["tgt_x"]), **STRETCH, key="live_beam")
    st.divider()
    st.button("Check Determinacy →", type="primary", on_click=goto, args=("determinacy",), **STRETCH)


def screen3():
    b = st.session_state.beam
    U = UNITS[b["unit"]]
    badge(2, "Determinacy Check")
    st.button("← Back to Edit Beam", on_click=goto, args=("draw",))
    st.header("Static Determinacy & Stability Check")
    st.plotly_chart(beam_fig(b, h=320, target=b["tgt_x"]), **STRETCH, key="s3_beam")
    a = analyze(b)
    st.markdown("#### Supports and their reaction unknowns")
    if not a["items"]:
        st.warning("The beam has no supports yet.")
    rows = []
    for s in a["items"]:
        r_i = RMAP[s["type"]]
        rows.append({"Support": f"Support {s['lab']}", "Type": s["type"], f"x ({U['L']})": pg(s["x"]),
                     "r_i (reaction unknowns)": str(r_i) if s["type"] != "Internal Hinge" else "c = 1 (hinge)"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    for s in a["items"]:
        lab, t = s["lab"], s["type"]
        if t == "Internal Hinge":
            st.latex(rf"\text{{Support }}{lab}:\ \text{{Internal hinge at }}x={pg(s['x'])}\,\mathrm{{{texu(U['L'])}}}\ \rightarrow\ c \mathrel{{+}}= 1")
        else:
            st.latex(rf"\text{{Support }}{lab}:\ \text{{{t} at }}x={pg(s['x'])}\,\mathrm{{{texu(U['L'])}}}\ \rightarrow\ r_{{{lab}}}={RMAP[t]}")
    terms = " + ".join(str(RMAP[s['type']]) for s in a["items"] if s["type"] != "Internal Hinge") or "0"
    st.latex(rf"r=\sum r_i = {terms} = {a['r']}")
    st.latex(rf"c={a['c']}\ \text{{(internal hinge conditions)}},\qquad \text{{equilibrium equations}} = 3 + c = {a['eq']}")
    rel = "=" if a["r"] == a["eq"] else (">" if a["r"] > a["eq"] else "<")
    st.latex(rf"r\ {rel}\ 3+c\quad\Longrightarrow\quad {a['r']}\ {rel}\ {a['eq']}")
    st.markdown("#### Geometric stability checks")
    for ok, t in a["checks"]:
        (st.success if ok else st.error)(("✅ " if ok else "❌ ") + t)
    st.divider()
    if a["status"] == "ok":
        st.success("Statically Determinate & Stable ($r = 3 + c$)")
        st.button("Next → Proceed to Conjugate Beam Calculation", type="primary", on_click=goto, args=("solve",), **STRETCH)
    else:
        st.error("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
                 "The Conjugate Beam Method only applies to statically determinate beams.")
        why = {"indeterminate": "r > 3 + c: there are more unknown reactions than equilibrium equations.",
               "unstable": "r < 3 + c, or the supports do not hold the beam in a stable position (mechanism)."}[a["status"]]
        st.info(why)
        st.button("← Modify Beam Supports", type="primary", on_click=goto, args=("draw",), **STRETCH)


def screen4():
    b = st.session_state.beam
    U = UNITS[b["unit"]]
    a = analyze(b)
    if a["status"] != "ok":
        st.session_state.screen = "determinacy"
        st.rerun()
    badge(3, "Conjugate Beam Solution")
    c = st.columns([1.4, 1, 4])
    c[0].button("← Back to Determinacy Check", on_click=goto, args=("determinacy",))
    c[1].button("← Edit Beam", on_click=goto, args=("draw",))
    st.header("Conjugate Beam Solution")

    # ---- target banner (can be changed any time)
    sts = stations(b)
    tl = lab_of(sts, b["tgt_x"]) or "T"
    card(f"🎯 <b>Target point:</b> {'Point ' + tl if tl != 'T' else 'custom point'} at x = {b['tgt_x']:.3f} {U['L']} — "
         f"slope θ and displacement Δ are solved here. You can switch the target below at any time.", "#fff6e8")
    target_selector(b, "s4")
    tl = lab_of(sts, b["tgt_x"]) or "T"

    ref_opts = {f"Point {s_['lab']} — {s_['what']} (x = {s_['x']:.2f} {U['L']})": s_["x"] for s_ in sts}
    if st.session_state.get("ref_sel") not in ref_opts:
        st.session_state.pop("ref_sel", None)
    xref = ref_opts[st.session_state.get("ref_sel", list(ref_opts)[0])]
    bj = json.dumps({k: v for k, v in b.items() if k not in ("nid", "ver")}, sort_keys=True)
    try:
        res = solve_all(bj, round(xref, 6), round(b["tgt_x"], 6))
    except Exception as e:  # pragma: no cover
        st.error(f"Could not solve this beam: {e}")
        return
    steps = res["steps"]
    F = res["figs"]

    # ---- show / hide all solutions (re-mounts the expanders with the new state)
    st.session_state.setdefault("exp_ver", 0)
    st.session_state.setdefault("show_all_prev", True)
    show_all = st.toggle("Show / Hide All Solutions", value=True, key="show_all")
    if show_all != st.session_state.show_all_prev:
        st.session_state.show_all_prev = show_all
        st.session_state.exp_ver += 1
    pad = "\u200b" * st.session_state.exp_ver
    for i in range(5):
        with st.expander(STEP_TITLES[i] + pad, expanded=show_all):
            if i == 2:
                st.selectbox("Choose Reference Point for Moment by Parts (A, B, C, D...)", list(ref_opts), key="ref_sel")
                hint("Any station gives the same final θ and Δ. All loads and reactions cantilever toward this one point.")
            render_blocks(steps[i])

    st.markdown("### Download")
    title = "Conjugate Beam Solution Report"
    banner = f"Target point {tl} at x = {b['tgt_x']:.3f} {U['L']}; moment-by-parts reference x = {xref:.3f} {U['L']}."
    extra = [("fig", ("Real shear V(x)", F["V"])), ("fig", ("Real bending moment M(x)", F["M"]))] + res["vm_blocks"]
    d1, d2 = st.columns(2)
    d1.download_button("📄 Download Solution Report (.html)", build_html(steps, extra, title, banner),
                       file_name="conjugate_beam_report.html", mime="text/html", **STRETCH)
    d2.download_button("📄 Download Solution Report (.txt)", build_txt(steps, extra, title, banner),
                       file_name="conjugate_beam_report.txt", mime="text/plain", **STRETCH)

    st.markdown("---")
    card("<b>Would you like us to show the Shear and Moment Diagram of this beam?</b>")
    yb, nb = st.columns(2)
    if yb.button("Yes", type="primary", **STRETCH):
        st.session_state.show_vm = True
    if nb.button("No", **STRETCH):
        st.session_state.show_vm = False
    if st.session_state.get("show_vm"):
        st.plotly_chart(F["V"], key="f_V", **STRETCH)
        st.plotly_chart(F["M"], key="f_M", **STRETCH)
        render_blocks(res["vm_blocks"])
    elif st.session_state.get("show_vm") is False:
        st.info("No problem – you can ask for them any time.")
    st.divider()
    st.button("Start New Beam", on_click=reset_beam, key="new_beam_bottom", **STRETCH)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
if "screen" not in st.session_state:
    st.session_state.screen = "welcome"
if "beam" not in st.session_state:
    st.session_state.beam = preset_beam(1)
    st.session_state.unit_sel = st.session_state.beam["unit"]

{"welcome": welcome, "definition": definition, "draw": screen2, "determinacy": screen3, "solve": screen4}[st.session_state.screen]()
