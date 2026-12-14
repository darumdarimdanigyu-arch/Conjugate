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
    "US Customary (kips, ft)": dict(L="ft", F="kips", w="kips/ft", M="kip·ft", EI="kip·ft²", E="ksi",
                                    I="in⁴", small="in", big="ft", f=12.0, toEI=lambda E, I: E * I / 144.0),
}
LENF = {"m": 1.0, "mm": 1e-3, "ft": 0.3048}
FORCEF = {"kN": 1e3, "N": 1.0, "kips": 4448.2216}
EPA = {"GPa": 1e9, "MPa": 1e6, "ksi": 6.894757e6}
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
    return u.replace("·", "\\cdot ").replace("²", "^{2}").replace("⁴", "^{4}")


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
    return dict(unit=unit, L=10.0, symbolic=True, ei_mode="const", ei_input="direct", EI=20000.0,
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
        b["L"] = 6.0
        add_sup(b, "Pin", 0); add_sup(b, "Roller", 6)
        add_load(b, "U", w=10.0, x1=0.0, x2=6.0)
    elif n == 2:
        b["L"] = 10.0
        add_sup(b, "Pin", 0); add_sup(b, "Roller", 7)
        add_load(b, "T", w1=0.0, w2=12.0, x1=0.0, x2=10.0)
    elif n == 3:
        b["L"] = 12.0
        b["ei_mode"] = "stepped"
        b["zones"] = [dict(id=nid(b), x1=0.0, x2=6.0, m=2.0), dict(id=nid(b), x1=6.0, x2=12.0, m=1.0)]
        add_sup(b, "Fixed", 0); add_sup(b, "Internal Hinge", 6); add_sup(b, "Roller", 12)
        add_load(b, "T", w1=6.0, w2=12.0, x1=0.0, x2=12.0)
        add_load(b, "P", P=10.0, x=9.0)
    else:
        b["L"] = 10.0
        add_sup(b, "Pin", 0); add_sup(b, "Roller", 5); add_sup(b, "Roller", 10)
        add_load(b, "U", w=10.0, x1=0.0, x2=10.0)
    return b


def convert_beam(b, old, new):
    """Convert every stored number from unit system `old` to `new`."""
    uo, un = UNITS[old], UNITS[new]
    lf = LENF[uo["L"]] / LENF[un["L"]]
    ff = FORCEF[uo["F"]] / FORCEF[un["F"]]
    b["L"] *= lf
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


def labelled(b):
    items = sorted(copy.deepcopy(b["sups"]), key=lambda s: (s["x"], s["id"]))
    for i, s in enumerate(items):
        s["lab"] = LABELS[i % 26]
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
def dist_terms(a, b_, w):
    ws = w.subs(X, S_)
    Vs = -sp.integrate(ws, (S_, a, X))
    Ms = -sp.integrate((X - S_) * ws, (S_, a, X))
    W = sp.integrate(w, (X, a, b_))
    Mo = sp.integrate(X * w, (X, a, b_))
    return [(a, Vs, Ms), (b_, -W - Vs, -(W * X - Mo) - Ms)]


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


def ev(T, xv, idx, incl=False):
    tot = ZERO
    for t in T:
        if (t[0] <= xv) if incl else (t[0] < xv):
            tot += t[idx].subs(X, xv)
    return tot


def merge(pw):
    out = []
    for p, q, e in pw:
        if out and sp.expand(out[-1][2] - e) == 0:
            out[-1] = (out[-1][0], q, out[-1][2])
        else:
            out.append((p, q, e))
    return out


def make_pw(T, idx, L, extra=()):
    bps = sorted({ZERO, L, *[t[0] for t in T if 0 <= t[0] <= L], *extra})
    out = []
    for p, q in zip(bps[:-1], bps[1:]):
        e = ZERO
        for t in T:
            if t[0] <= p:
                e += t[idx]
        out.append((p, q, sp.expand(e)))
    return merge(out)


def solve_static(L, sups, hinges, loads, names):
    unk, reac = [], []
    for (xs, tp, lb) in sups:
        if tp in ("pin", "roller", "fixed"):
            s = sp.Symbol(f"{names[0]}_{{{lb}}}"); unk.append(s); reac.append(("F", xs, s))
        if tp in ("fixed", "guided"):
            s = sp.Symbol(f"{names[1]}_{{{lb}}}"); unk.append(s); reac.append(("C", xs, s))
    T = terms_from(list(loads) + reac)
    eqs = [("vertical equilibrium  \\sum F_y = 0", ev(T, L, 1, True)),
           ("moment equilibrium about the right end  \\sum M_{x=L} = 0", ev(T, L, 2, True))]
    for xh in hinges:
        eqs.append((f"hinge condition  M(x={tn(float(xh))}) = 0", ev(T, xh, 2, False)))
    if len(eqs) != len(unk):
        raise ValueError("not statically determinate")
    A, bv = sp.linear_eq_to_matrix([e for _, e in eqs], unk)
    if A.det() == 0:
        raise ValueError("singular")
    solv = dict(zip(unk, list(A.LUsolve(bv))))
    Ts = [(a, V.subs(solv), M.subs(solv)) for a, V, M in T]
    return dict(unk=unk, sol=solv, eqs=eqs, T=Ts, reac=reac)


def conj_setup(L, real_items):
    """Real supports -> conjugate supports (list of (x, code, label), hinges, rows for table)."""
    sups, hinges, rows = [], [], []
    have0 = haveL = False
    for s in real_items:
        xs, tp, lb = R(s["x"]), s["type"], s["lab"]
        end = xs == 0 or xs == L
        if tp == "Free Overhang":
            rows.append((f"Support {lb}: Free overhang, x = {pg(s['x'])}", "no conjugate effect"))
            continue
        if tp == "Internal Hinge":
            sups.append((xs, "roller", lb))
            rows.append((f"Support {lb}: Internal hinge, x = {pg(s['x'])}", "Interior roller (V* jumps = slope jump, M* = Δ free)"))
            continue
        if xs == 0: have0 = True
        if xs == L: haveL = True
        if tp in ("Pin", "Roller"):
            if end:
                sups.append((xs, "roller", lb)); rows.append((f"Support {lb}: {tp}, x = {pg(s['x'])} (end)", "End pin (Δ = 0, θ free)"))
            else:
                hinges.append(xs); rows.append((f"Support {lb}: {tp}, x = {pg(s['x'])} (interior)", "Interior hinge (M* = Δ = 0, θ free)"))
        elif tp == "Fixed":
            rows.append((f"Support {lb}: Fixed, x = {pg(s['x'])}", "Free end (V* = 0, M* = 0)"))
        elif tp == "Guided":
            sups.append((xs, "guided", lb)); rows.append((f"Support {lb}: Guided, x = {pg(s['x'])}", "Guided end (V* = 0, M* free)"))
    if not have0:
        sups.append((ZERO, "fixed", "left")); rows.append(("Free left end, x = 0", "Fixed end (V* ≠ 0, M* ≠ 0)"))
    if not haveL:
        sups.append((L, "fixed", "right")); rows.append(("Free right end, x = L", "Fixed end (V* ≠ 0, M* ≠ 0)"))
    sups.sort(key=lambda t: t[0])
    return sups, hinges, rows


def ei_intervals(b, L):
    if b["ei_mode"] != "stepped" or not b["zones"]:
        return [(ZERO, L, sp.Integer(1))]
    zs = [(max(ZERO, R(z["x1"])), min(L, R(z["x2"])), R(z["m"])) for z in b["zones"] if z["x2"] > z["x1"]]
    bps = sorted({ZERO, L, *[v for z in zs for v in (z[0], z[1])]})
    out = []
    for p, q in zip(bps[:-1], bps[1:]):
        m = sp.Integer(1)
        mid = (p + q) / 2
        for z in zs:
            if z[0] <= mid <= z[1]:
                m = z[2]
        out.append((p, q, m))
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
        d = sp.diff(e, X)
        if d != 0:
            co = [float(c) for c in sp.Poly(d, X).all_coeffs()]
            for rt in np.roots(co) if len(co) > 1 else []:
                if abs(rt.imag) < 1e-9 and float(p) < rt.real < float(q):
                    cand.append(float(rt.real))
        for cx in cand:
            pts.append((cx, float(e.subs(X, sp.nsimplify(cx, rational=True)))))
    return max(pts, key=lambda t: t[1]), min(pts, key=lambda t: t[1])


def pw_tex(name, pw, sym, unit_tex=""):
    rows = []
    for p, q, e in pw:
        body = tex(e)
        if sym:
            body = r"\frac{1}{EI}\left(" + body + r"\right)"
        rows.append(f"{body} & {tn(float(p))}\\le x\\le {tn(float(q))}")
    return name + "=\\begin{cases}" + r"\\ ".join(rows) + "\\end{cases}" + unit_tex


# ----------------------------------------------------------------------------
# The complete solution
# ----------------------------------------------------------------------------
def _solve_all(bj, method, xref_in):
    b = json.loads(bj)
    U = UNITS[b["unit"]]
    sym = b["symbolic"]
    L = R(b["L"])
    Lf = float(L)
    EI0 = sp.Integer(1) if sym else R(effective_EI(b))
    items = labelled(b)
    lu, fu = U["L"], U["F"]
    uL, uF, uM = texu(lu), texu(fu), texu(U["M"])
    sups, hinges = real_support_lists(items)
    eis = ei_intervals(b, L)
    ei_bps = sorted({p for p, q, m in eis} | {q for p, q, m in eis})
    blocks, out = [], {}

    # ---- 1. real reactions
    rl = real_loads(b, L)
    rs = solve_static(L, sups, hinges, rl, ("R", "M"))
    blocks.append(("h", "1. Real beam – support reactions (equilibrium)"))
    blocks.append(("p", "Sign convention: downward loads are positive, upward reactions are positive. "
                        "Clockwise couples are positive. Positive M = sagging (tension at the bottom)."))
    for d, e in rs["eqs"]:
        blocks.append(("tex", d + r":\quad " + tex(e) + " = 0"))
    for s_ in rs["unk"]:
        unit = uF if s_.name.startswith("R") else uM
        blocks.append(("tex", sp.latex(s_) + " = " + tn(float(rs["sol"][s_])) + r"\,\mathrm{" + unit + "}"))
    Vr = make_pw(rs["T"], 1, L)
    Mr = make_pw(rs["T"], 2, L)
    blocks.append(("h", "2. Real shear V(x) and bending moment M(x)"))
    blocks.append(("tex", pw_tex("V(x)", Vr, False, r"\ \mathrm{" + uF + "}")))
    blocks.append(("tex", pw_tex("M(x)", Mr, False, r"\ \mathrm{" + uM + "}")))

    # ---- 2. conjugate beam
    csups, chinges, crows = conj_setup(L, items)
    blocks.append(("h", "3. Transform the real beam into the conjugate beam"))
    blocks.append(("p", "Conjugate loading = M/EI (positive M/EI acts upward).  V* = θ  and  M* = Δ.  "
                        "Support conversion (real → conjugate):"))
    blocks.append(("tbl", pd.DataFrame(crows, columns=["Real support", "Conjugate support"])))

    loads_full = list(rl)
    for k, xx, s_ in rs["reac"]:
        loads_full.append((k, xx, rs["sol"][s_], str(s_)))
    xref = None
    parts_rows, plot_parts, elastic = [], [], []
    if method == "A":
        # reference support
        xref = R(xref_in)
        parts = moment_parts(loads_full, xref)
        blocks.append(("h", f"4. Moment diagram by parts, referenced to x = {pg(float(xref))} {lu}"))
        blocks.append(("p", "Every force, reaction, load and couple on each side of the reference point is "
                            "'cantilevered' toward it. Distributed loads are drawn as extended loads minus the "
                            "extension. Each part is cut at the EI-step boundaries and divided by its EI multiplier."))
        k_ = 0
        for p in parts:
            f = part_expr(p)
            for (ea, ec, m) in eis:
                lo, hi = max(p["lo"], ea), min(p["hi"], ec)
                if hi <= lo:
                    continue
                k_ += 1
                fm = sp.expand(f / (m * EI0))
                A = sp.integrate(fm, (X, lo, hi))
                Ax = sp.integrate(X * fm, (X, lo, hi))
                xb = Ax / A if A != 0 else (lo + hi) / 2
                h1, h2 = fm.subs(X, lo), fm.subs(X, hi)
                near_zero = (lo == p["s0"]) if p["left"] else (hi == p["s0"])
                shape = {0: "rectangle", 1: "triangle", 2: "parabolic spandrel", 3: "cubic spandrel"}[p["n"]]
                if p["n"] > 0 and not near_zero:
                    shape = "truncated " + shape
                far = hi if p["left"] else lo
                bw = hi - lo
                if p["n"] == 0:
                    formula = "A = b·h"
                elif near_zero:
                    formula = f"A = b·h/{p['n'] + 1}"
                else:
                    formula = f"A = (b₂h₂ − b₁h₁)/{p['n'] + 1}"
                elast = ("W", lo, hi, -fm, "")
                elastic.append(elast)
                plot_parts.append(dict(label=p["label"], lo=float(lo), hi=float(hi), f=fm, A=float(A),
                                       xb=float(xb), n=p["n"], shape=shape))
                parts_rows.append({"#": k_, "Source": p["label"], "Shape": shape, "n": p["n"],
                                   "x from": pg(float(lo)), "x to": pg(float(hi)),
                                   "b": pg(float(bw)), "h left": pg(float(h1)), "h right": pg(float(h2)),
                                   "Area A": pg(float(A)), "x̄ (abs.)": pg(float(xb)),
                                   "x̄ from ref": pg(float(xb - xref)), "A·x̄": pg(float(A * xb)),
                                   "Formula": formula})
        df = pd.DataFrame(parts_rows)
        blocks.append(("h", "Area & centroid table  (ordinates are M/EI" + (" in units of 1/EI)" if sym else ")")))
        blocks.append(("tbl", df))
        sA = sum(r["A"] for r in plot_parts)
        sAx = sum(r["A"] * r["xb"] for r in plot_parts)
        blocks.append(("tex", r"\sum A_i = " + tn(sA) + r"\qquad \sum A_i\bar{x}_i = " + tn(sAx)))
        blocks.append(("p", "A positive area is an upward elastic load on the conjugate beam, a negative area acts downward."))
    else:
        blocks.append(("h", "4. Combined M/EI diagram (composite piecewise polynomial)"))
        for (p, q, e) in Mr:
            cuts = sorted({p, q, *[t for t in ei_bps if p < t < q]})
            for a, c in zip(cuts[:-1], cuts[1:]):
                m = mult_at(eis, (a + c) / 2)
                elastic.append(("W", a, c, -sp.expand(e / (m * EI0)), ""))
        mei = [(el[1], el[2], -el[3]) for el in elastic]
        blocks.append(("tex", pw_tex(r"\frac{M(x)}{EI}", merge(mei), sym)))
        blocks.append(("p", "Degrees: UDL → M is degree 2, triangular load → degree 3; "
                            "integrating gives θ (degree ≤ 4) and Δ (degree ≤ 5)."))

    # ---- 3. conjugate reactions
    cs = solve_static(L, csups, chinges, elastic, ("R^*", "M^*"))
    blocks.append(("h", "5. Conjugate beam statics – conjugate reactions"))
    blocks.append(("p", "Equilibrium of the conjugate beam loaded with the elastic loads"
                        + (" (ΣA and ΣA·x̄ from the table)" if method == "A" else "") + ":"))
    for d, e in cs["eqs"]:
        blocks.append(("tex", d.replace("F_y", "F^*_y").replace("M_{x=L}", "M^*_{x=L}").replace("M(x=", "M^*(x=")
                       + r":\quad " + tex(e) + " = 0"))
    for s_ in cs["unk"]:
        v = float(cs["sol"][s_])
        blocks.append(("tex", sp.latex(s_) + " = " + (tn(v) + ("/EI" if sym else ""))))
    Vc = make_pw(cs["T"], 1, L)
    Mc = make_pw(cs["T"], 2, L)

    blocks.append(("h", "6. Slope θ(x) = V*(x) and deflection Δ(x) = M*(x)"))
    if method == "A":
        blocks.append(("p", "V*(x) = (conjugate reactions to the left of x) + (elastic-load areas to the left of x);  "
                            "M*(x) = Σ R*·(x − xᵢ) + Σ Aᵢ·(x − x̄ᵢ) for the portion of each part left of x."))
    else:
        blocks.append(("p", "θ(x) = θ(x_k) + ∫ M/EI ds   and   Δ(x) = Δ(x_k) + ∫ θ ds  on each interval, "
                            "integrated exactly (no numerical approximation)."))
    blocks.append(("tex", pw_tex(r"\theta(x)=V^*(x)", Vc, sym, r"\ \mathrm{rad}")))
    blocks.append(("tex", pw_tex(r"\Delta(x)=M^*(x)", Mc, sym, r"\ \mathrm{" + texu(lu) + "}")))
    f_s = U["f"]
    blocks.append(("tex", r"\Delta\ [\mathrm{" + texu(U["small"]) + r"}] = " + tn(f_s) + r"\times\Delta\ [\mathrm{" + uL + "}]"))

    # ---- key results table
    keyx = sorted({0.0, Lf, *[float(R(s['x'])) for s in items]})
    rows = []
    sfx = "/EI" if sym else ""
    for xv in keyx:
        thL, thR = pw_at(Vc, xv, "L"), pw_at(Vc, xv, "R")
        dl = pw_at(Mc, xv, "R")
        deg = 180 / np.pi
        rows.append({"x": f"{pg(xv)} {lu}",
                     "θ (x⁻) rad": pg(thL) + sfx, "θ (x⁺) rad": pg(thR) + sfx,
                     "θ (x⁺) deg": pg(thR * deg) + sfx,
                     f"Δ [{U['small']}]": pg(dl * f_s) + sfx, f"Δ [{lu}]": pg(dl) + sfx})
    (xmx, vmx), (xmn, vmn) = pw_extrema(Mc)
    big = (xmx, vmx) if abs(vmx) >= abs(vmn) else (xmn, vmn)
    rows.append({"x": f"max |Δ| at {pg(big[0])} {lu}", "θ (x⁻) rad": "", "θ (x⁺) rad": "", "θ (x⁺) deg": "",
                 f"Δ [{U['small']}]": pg(big[1] * f_s) + sfx, f"Δ [{lu}]": pg(big[1]) + sfx})
    blocks.append(("h", "7. Results"))
    blocks.append(("tbl", pd.DataFrame(rows)))
    out["maxdef"] = big

    # ---- V & M extra
    (xm1, vm1), (xm2, vm2) = pw_extrema(Mr)
    (xv1, vv1), (xv2, vv2) = pw_extrema(Vr)
    vm_blocks = [("h", "Real shear force and bending moment"),
                 ("tex", pw_tex("V(x)", Vr, False, r"\ \mathrm{" + uF + "}")),
                 ("tex", pw_tex("M(x)", Mr, False, r"\ \mathrm{" + uM + "}")),
                 ("tex", r"V_{max}=" + tn(vv1) + r"\ (x=" + tn(xv1) + r"),\quad V_{min}=" + tn(vv2) + r"\ (x=" + tn(xv2) + ")"),
                 ("tex", r"M_{max}=" + tn(vm1) + r"\ (x=" + tn(xm1) + r"),\quad M_{min}=" + tn(vm2) + r"\ (x=" + tn(xm2) + ")")]

    # ---- figures
    figs = dict()
    figs["real"] = fig_real(b, rs, items)
    figs["conj"] = fig_conj(Lf, csups, chinges, elastic, plot_parts if method == "A" else None, sym, U)
    figs["theta"] = fig_curve(Vc, Lf, "Slope θ(x) = V*(x)", "θ (rad)" + (" × EI" if sym else ""), "#d62728", sups, csups=None)
    figs["delta"] = fig_curve(Mc, Lf, "Deflection Δ(x) = M*(x)", f"Δ ({lu})" + (" × EI" if sym else ""), "#1f77b4", sups, csups=None)
    figs["V"] = fig_curve(Vr, Lf, "Real shear force V(x)", f"V ({fu})", "#2ca02c", sups, extrema=((xv1, vv1), (xv2, vv2)))
    figs["M"] = fig_curve(Mr, Lf, "Real bending moment M(x)", f"M ({U['M']})", "#9467bd", sups, extrema=((xm1, vm1), (xm2, vm2)))
    if method == "A":
        figs["parts"] = fig_parts(Lf, plot_parts, float(xref), sym, U)
    out.update(dict(blocks=blocks, vm_blocks=vm_blocks, figs=figs, Vc=Vc, Mc=Mc, Vr=Vr, Mr=Mr,
                    reactions={str(k): float(v) for k, v in rs["sol"].items()}, cons={str(k): float(v) for k, v in cs["sol"].items()},
                    sym=sym, parts=parts_rows))
    return out


solve_all = st.cache_data(show_spinner="Solving…", max_entries=24)(_solve_all)


# ----------------------------------------------------------------------------
# Graphics
# ----------------------------------------------------------------------------
BLUE, RED, GREEN, GREY = "#1f77b4", "#d62728", "#2ca02c", "#555"


def base_layout(fig, L, h=330, title=None, ytitle=None, hide_y=True, xunit="m"):
    pad = max(L * 0.06, 1e-6)
    fig.update_layout(height=h, margin=dict(l=70, r=30, t=40 if title else 15, b=45), title=title,
                      plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
                      font=dict(family="Arial, Helvetica, sans-serif", size=12),
                      xaxis=dict(range=[-pad, L + pad], title=f"x ({xunit})", zeroline=False, gridcolor="#eee"),
                      yaxis=dict(title=ytitle, showgrid=not hide_y, zeroline=False, gridcolor="#eee",
                                 showticklabels=not hide_y, fixedrange=False))
    return fig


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


def draw_beam_base(fig, b, items, H, U, show_dims=True):
    L = b["L"]
    eis = ei_intervals(b, R(L))
    for p, q, m in eis:
        w = 6 * float(m) ** 0.6
        fig.add_trace(go.Scatter(x=[float(p), float(q)], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=w), hoverinfo="skip"))
        if m != 1:
            fig.add_annotation(x=(float(p) + float(q)) / 2, y=0.2 * H, text=f"{pg(float(m))}EI", showarrow=False, font=dict(size=11, color="#2b3a55"), yshift=8)
    for x_, code, lab in real_support_marks(items):
        add_support(fig, x_, code, H, L)
        fig.add_annotation(x=x_, y=-0.62 * H, text=f"<b>{lab}</b>", showarrow=False, font=dict(size=12, color="#333"), yshift=-4)
    if show_dims:
        xs = sorted({0.0, float(L), *[s["x"] for s in items if s["type"] != "Free Overhang"]})
        yd = -1.2 * H
        for a, c in zip(xs[:-1], xs[1:]):
            if c - a < 1e-9:
                continue
            fig.add_annotation(x=c, y=yd, ax=a, ay=yd, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, startarrowhead=2, arrowwidth=1, arrowcolor="#888", text="")
            fig.add_annotation(x=(a + c) / 2, y=yd, text=f"{pg(c - a)} {U['L']}", showarrow=False, yshift=9, font=dict(size=10, color="#666"))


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


def beam_fig(b, items=None, h=330):
    U = UNITS[b["unit"]]
    items = items or labelled(b)
    L = b["L"]
    H = L * 0.1
    fig = go.Figure()
    draw_beam_base(fig, b, items, H, U)
    draw_loads(fig, b, H, U)
    base_layout(fig, L, h, xunit=U["L"])
    fig.update_yaxes(range=[-1.7 * H, 1.9 * H])
    return fig


def fig_real(b, rs, items):
    U = UNITS[b["unit"]]
    L = b["L"]
    H = L * 0.1
    fig = go.Figure()
    draw_beam_base(fig, b, items, H, U, show_dims=False)
    draw_loads(fig, b, H, U)
    for k, xx, s_ in rs["reac"]:
        v = float(rs["sol"][s_])
        if k == "F" and abs(v) > 1e-12:
            sg = 1 if v > 0 else -1
            arrow(fig, float(xx), -1.0 * H * sg, -0.14 * H * sg, GREEN, f"{sp.latex(s_).replace('_', '').replace('{', '').replace('}', '')}={pg(v)} {U['F']}", -1.12 * H * sg)
        elif k == "C" and abs(v) > 1e-12:
            fig.add_annotation(x=float(xx), y=-0.75 * H, text=f"{'↻' if v > 0 else '↺'} M={pg(abs(v))} {U['M']}", showarrow=False, font=dict(color=GREEN, size=11))
    base_layout(fig, L, 300, title="① Real beam (loads and reactions)", xunit=U["L"])
    fig.update_yaxes(range=[-1.7 * H, 1.9 * H])
    return fig


PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def fig_conj(L, csups, chinges, elastic, parts, sym, U):
    fig = go.Figure()
    curves = []
    for i, el in enumerate(elastic):
        a, c, f = float(el[1]), float(el[2]), sp.expand(-el[3])
        t = np.linspace(a, c, 50)
        y = np.asarray(sp.lambdify(X, f, "numpy")(t), dtype=float) * np.ones_like(t)
        curves.append((t, y, i))
    H = max([np.abs(y).max() for _, y, _ in curves] + [1e-12])
    for t, y, i in curves:
        col = PALETTE[i % len(PALETTE)] if parts else (BLUE)
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[y, np.zeros_like(t)], mode="lines", fill="toself",
                                 fillcolor=col, opacity=0.35, line=dict(color=col, width=1.2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=5), hoverinfo="skip"))
    for (xs, code, lab) in csups:
        add_support(fig, float(xs), code, H, L)
    for xh in chinges:
        add_support(fig, float(xh), "hinge", H, L)
    base_layout(fig, L, 330, title="② Conjugate beam loaded with M/EI" + (" (parts)" if parts else "") + (" – in units of 1/EI" if sym else ""), xunit=U["L"])
    fig.update_yaxes(showticklabels=True, showgrid=True, title="M/EI", range=[-1.6 * H, 1.6 * H], tickformat=".3g")
    return fig


def fig_parts(L, parts, xref, sym, U):
    fig = go.Figure()
    H = max([abs(float(p["f"].subs(X, p["lo"]))) for p in parts] + [abs(float(p["f"].subs(X, p["hi"]))) for p in parts] + [1e-12])
    for i, p in enumerate(parts):
        t = np.linspace(p["lo"], p["hi"], 50)
        y = np.asarray(sp.lambdify(X, p["f"], "numpy")(t), dtype=float) * np.ones_like(t)
        col = "#1f77b4" if p["A"] >= 0 else "#d62728"
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[y, np.zeros_like(t)], mode="lines", fill="toself", fillcolor=col, opacity=0.25,
                                 line=dict(color=col, width=1.3), name=p["label"],
                                 hovertemplate=f"{p['label']}<br>{p['shape']} (n={p['n']})<br>A={pg(p['A'])}, x̄={pg(p['xb'])}<extra></extra>"))
        ym = y[np.argmax(np.abs(y))]
        fig.add_annotation(x=p["xb"], y=ym * 0.6 if p["n"] else ym * 0.5,
                           text=f"{p['label']}<br>n={p['n']}, A={pg(p['A'], 3)}<br>x̄={pg(p['xb'], 3)}",
                           showarrow=False, font=dict(size=9, color=col), bgcolor="rgba(255,255,255,0.7)")
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=4), hoverinfo="skip"))
    fig.add_vline(x=xref, line_dash="dash", line_color="#ff7f0e", annotation_text="reference", annotation_position="top")
    base_layout(fig, L, 380, title="Moment diagram by parts (M/EI by parts)" + (" – ordinates are M, divide by EI" if sym else ""), xunit=U["L"])
    fig.update_yaxes(showticklabels=True, showgrid=True, range=[-1.5 * H, 1.5 * H], tickformat=".3g", title="M/EI")
    return fig


def fig_curve(pw, L, title, ytitle, color, sups, extrema=None, csups=None):
    t, y = pw_curve(pw, 80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=color, width=2.5), fill="tozeroy",
                             fillcolor=color.replace("#", "#") + "22" if color.startswith("#") else color,
                             hovertemplate="x=%{x:.4g}<br>y=%{y:.5g}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color="#2b3a55", width=2), hoverinfo="skip"))
    for (xs, code, lab) in sups:
        fig.add_vline(x=float(xs), line_dash="dot", line_color="#bbb")
    if extrema:
        for (xx, vv) in extrema:
            fig.add_annotation(x=xx, y=vv, text=f"{pg(vv)}", showarrow=True, arrowhead=2, ax=0, ay=-28 if vv >= 0 else 28, font=dict(size=11, color=color))
    base_layout(fig, L, 280, title=title, ytitle=ytitle, hide_y=False, xunit="")
    ymin, ymax = float(np.min(y)), float(np.max(y))
    span = max(ymax - ymin, 1e-12)
    fig.update_yaxes(range=[min(ymin, 0) - 0.2 * span, max(ymax, 0) + 0.2 * span], tickformat=".3g")
    return fig


# ----------------------------------------------------------------------------
# Report export (self-contained, inline CSS, no CDN)
# ----------------------------------------------------------------------------
def build_html(blocks, figs, title):
    css = ("body{font-family:Arial,Helvetica,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}"
           "h1{color:#1a3c6e}h3{color:#1a3c6e;border-bottom:2px solid #dde;padding-bottom:4px;margin-top:28px}"
           ".tex{background:#f5f7fb;border-left:4px solid #1a3c6e;padding:8px 12px;font-family:Consolas,monospace;"
           "white-space:pre-wrap;overflow-x:auto;font-size:13px}table{border-collapse:collapse;font-size:13px;margin:8px 0}"
           "td,th{border:1px solid #ccd;padding:4px 8px}th{background:#eef}.note{color:#666;font-size:12px}")
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_html.escape(title)}</title><style>{css}</style>"
             f"<script>{pyo.get_plotlyjs()}</script></head><body><h1>{_html.escape(title)}</h1>"
             f"<p class='note'>Generated {datetime.datetime.now():%Y-%m-%d %H:%M} – fully offline report. "
             "Equations are shown as LaTeX source.</p>"]
    for cap, fg in figs:
        parts.append(f"<h3>{_html.escape(cap)}</h3>" + fg.to_html(full_html=False, include_plotlyjs=False, config=dict(displaylogo=False)))
    for kind, c in blocks:
        if kind == "h":
            parts.append(f"<h3>{_html.escape(c)}</h3>")
        elif kind == "p":
            parts.append(f"<p>{_html.escape(c)}</p>")
        elif kind == "tex":
            parts.append(f"<div class='tex'>{_html.escape(c)}</div>")
        else:
            parts.append(c.to_html(index=False, border=0))
    parts.append("</body></html>")
    return "".join(parts)


def build_txt(blocks, title):
    out = [title, "=" * len(title), ""]
    for kind, c in blocks:
        if kind == "h":
            out += ["", c, "-" * len(c)]
        elif kind in ("p", "tex"):
            out.append(c)
        else:
            out.append(c.to_string(index=False))
    return "\n".join(out)


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def badge(n, text):
    st.markdown(
        f"<div style='display:inline-block;background:#1a3c6e;color:white;padding:4px 14px;border-radius:16px;"
        f"font-weight:600;font-size:14px;margin-bottom:6px'>Step {n} of 4</div> "
        f"<span style='color:#555;font-size:14px;margin-left:8px'>{text}</span>", unsafe_allow_html=True)


def card(html_inner, color="#f3f6fb"):
    st.markdown(f"<div style='background:{color};border:1px solid #dde3ee;border-radius:10px;padding:14px 18px;margin:8px 0'>{html_inner}</div>",
                unsafe_allow_html=True)


def go_step(n):
    st.session_state.step = n


def hint(t):
    st.caption("💡 " + t)


def render_blocks(blocks):
    for kind, c in blocks:
        if kind == "h":
            st.markdown("#### " + c)
        elif kind == "p":
            st.markdown(c)
        elif kind == "tex":
            st.latex(c)
        else:
            st.dataframe(c, hide_index=True, **STRETCH)


def on_unit_change():
    b = st.session_state.beam
    new = st.session_state.unit_sel
    if new != b["unit"]:
        convert_beam(b, b["unit"], new)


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
    b = make_beam()
    st.session_state.beam = b
    st.session_state.unit_sel = b["unit"]
    st.session_state.show_vm = None
    st.session_state.step = 1


def _sync(src, dst):
    st.session_state[dst] = st.session_state[src]


def delete_item(key, id_):
    b = st.session_state.beam
    b[key] = [x for x in b[key] if x["id"] != id_]


def clamp_key(k, lo, hi):
    if k in st.session_state:
        try:
            st.session_state[k] = float(min(max(st.session_state[k], lo), hi))
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Screens
# ----------------------------------------------------------------------------
def screen1():
    badge(1, "Welcome")
    st.title("👋 Hello & Welcome to the Conjugate Beam Solver")
    card("The <b>Conjugate Beam Method</b> replaces the real beam with a fictitious <i>conjugate beam</i> of the same length, "
         "with transformed supports, and loads it with the real beam's <b>M/EI diagram</b>. Then the conjugate "
         "<b>shear V*</b> equals the real <b>slope θ</b>, and the conjugate <b>bending moment M*</b> equals the real "
         "<b>deflection Δ</b> — so a calculus problem becomes simple statics.")
    st.markdown("#### Support conversion: real beam → conjugate beam")
    st.plotly_chart(conversion_chart(), key="conv_chart", **STRETCH)
    st.button("Next → Draw Your Beam", type="primary", on_click=go_step, args=(2,), **STRETCH)


def screen2():
    b = st.session_state.beam
    ver = b["ver"]
    U = UNITS[b["unit"]]
    badge(2, "Draw your beam")
    st.button("← Back to Intro", on_click=go_step, args=(1,))
    st.header("Draw Your Beam")
    ph = st.empty()

    # ---------------- units / stiffness
    st.subheader("1 · Units & length")
    st.selectbox("Unit system", list(UNITS), index=list(UNITS).index(b["unit"]), key="unit_sel", on_change=on_unit_change)
    hint(f"Lengths in {U['L']}, point loads in {U['F']}, distributed loads in {U['w']}, moments in {U['M']}. "
         "Switching units converts every value you already entered.")
    b["L"] = st.number_input(f"Beam length L ({U['L']})", min_value=0.001, value=float(b["L"]), key=f"L_{ver}", format="%g")
    L = b["L"]

    st.subheader("2 · Flexural rigidity (EI)")
    b["symbolic"] = st.checkbox("Symbolic EI mode — show answers in terms of 1/EI", value=b["symbolic"], key=f"sym_{ver}")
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
    stepped = st.checkbox("Stepped / varying EI zones", value=b["ei_mode"] == "stepped", key=f"eim_{ver}")
    b["ei_mode"] = "stepped" if stepped else "const"
    if stepped:
        if not b["zones"]:
            b["zones"].append(dict(id=nid(b), x1=0.0, x2=float(L), m=1.0))
        st.caption("Each zone has stiffness k × EI (e.g. 2, 1.5, 0.5). Zones must be contiguous from 0 to L.")
        for z in list(b["zones"]):
            cc = st.columns([3, 3, 3, 0.8])
            kx1, kx2 = f"zx1_{z['id']}_{ver}", f"zx2_{z['id']}_{ver}"
            clamp_key(kx1, 0, L); clamp_key(kx2, 0, L)
            z["x1"] = cc[0].number_input(f"x₁ ({U['L']})", 0.0, float(L), float(min(z["x1"], L)), key=kx1, format="%g")
            z["x2"] = cc[1].number_input(f"x₂ ({U['L']})", 0.0, float(L), float(min(z["x2"], L)), key=kx2, format="%g")
            z["m"] = cc[2].number_input("k (EI × k)", 0.01, 100.0, float(z["m"]), key=f"zm_{z['id']}_{ver}", format="%g")
            cc[3].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
            cc[3].button("🗑", key=f"zd_{z['id']}_{ver}", on_click=delete_item, args=("zones", z["id"]))
        zs = sorted((z["x1"], z["x2"]) for z in b["zones"])
        contiguous = bool(zs) and abs(zs[0][0]) < 1e-9 and abs(zs[-1][1] - L) < 1e-9 and all(abs(p[1] - q[0]) < 1e-9 for p, q in zip(zs[:-1], zs[1:]))
        if not contiguous:
            st.warning("Zones are not contiguous from 0 to L. Any uncovered length is treated as 1 × EI, and overlaps use the later zone.")
        if st.button("+ Add EI zone", key=f"zadd_{ver}"):
            last = max((z["x2"] for z in b["zones"]), default=0.0)
            b["zones"].append(dict(id=nid(b), x1=float(min(last, L)), x2=float(L), m=1.0)); st.rerun()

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

    # ---------------- presets
    st.subheader("5 · Quick presets")
    pc = st.columns(4)
    for i, (col, name) in enumerate(zip(pc, ["Simply Supported UDL", "Overhanging + Triangular Load",
                                             "Stepped 2EI/EI + Hinge + Trapezoid", "Indeterminate 3-Support Beam"]), start=1):
        col.button(name, key=f"pre{i}", on_click=load_preset, args=(i,), **STRETCH)

    ph.plotly_chart(beam_fig(b), **STRETCH, key="live_beam")
    st.divider()
    st.button("Check Determinacy →", type="primary", on_click=go_step, args=(3,), **STRETCH)


def screen3():
    b = st.session_state.beam
    U = UNITS[b["unit"]]
    badge(3, "Static determinacy & stability check")
    st.button("← Back to Edit Beam", on_click=go_step, args=(2,))
    st.header("Static Determinacy & Stability Check")
    st.plotly_chart(beam_fig(b, h=300), **STRETCH, key="s3_beam")
    a = analyze(b)
    st.markdown("#### Supports and their reaction unknowns")
    if not a["items"]:
        st.warning("The beam has no supports yet.")
    rows = []
    for s in a["items"]:
        r_i = RMAP[s["type"]]
        rows.append({"Support": f"Support {s['lab']}", "Type": s["type"], f"x ({U['L']})": pg(s["x"]),
                     "r_i (reaction unknowns)": r_i if s["type"] != "Internal Hinge" else "c = 1 (hinge)"})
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
        st.button("Next → Proceed to Conjugate Beam Calculation", type="primary", on_click=go_step, args=(4,), **STRETCH)
    else:
        st.error("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
                 "The Conjugate Beam Method only applies to statically determinate beams.")
        why = {"indeterminate": "r > 3 + c: there are more unknown reactions than equilibrium equations.",
               "unstable": "r < 3 + c, or the supports do not hold the beam in a stable position (mechanism)."}[a["status"]]
        st.info(why)
        st.button("← Modify Beam Supports", type="primary", on_click=go_step, args=(2,), **STRETCH)


def screen4():
    b = st.session_state.beam
    U = UNITS[b["unit"]]
    a = analyze(b)
    if a["status"] != "ok":
        st.session_state.step = 3
        st.rerun()
    badge(4, "Conjugate beam calculation & solution")
    c = st.columns([1, 1, 4])
    c[0].button("← Back to Determinacy Check", on_click=go_step, args=(3,))
    c[1].button("Start New Beam", on_click=reset_beam)
    st.header("Conjugate Beam Solution")
    method = st.radio("Solution method", ["Option A: Moment Diagram by Parts (Area-Moment / Centroid Method)",
                                          "Option B: Composite / Piecewise Polynomial Integration"], index=0)
    m = "A" if method.startswith("Option A") else "B"
    xref = 0.0
    if m == "A":
        opts = {f"At Support {s['lab']} ({s['type']}, x = {s['x']:.2f} {U['L']})": s["x"] for s in a["items"] if s["type"] in CODE}
        if st.session_state.get("ref_sel") not in opts:
            st.session_state.pop("ref_sel", None)
        pick = st.selectbox("Reference point for the moment diagram by parts", list(opts), key="ref_sel")
        xref = opts[pick]
        hint("Pick any support: the final slope and deflection are the same whichever reference you choose.")
    bj = json.dumps({k: v for k, v in b.items() if k not in ("nid", "ver")}, sort_keys=True)
    try:
        res = solve_all(bj, m, round(xref, 6))
    except Exception as e:  # pragma: no cover
        st.error(f"Could not solve this beam: {e}")
        return
    F = res["figs"]
    if m == "A":
        st.plotly_chart(F["parts"], **STRETCH, key="f_parts")
    st.markdown("### Diagrams")
    st.plotly_chart(F["real"], **STRETCH, key="f_real")
    st.plotly_chart(F["conj"], **STRETCH, key="f_conj")
    L = b["L"]
    xp = st.slider(f"Probe position x ({U['L']})", 0.0, float(L), float(L) / 2, step=float(f"{max(L / 400, 1e-6):.2g}"), key="probe")
    th, dl = res["Vc"], res["Mc"]
    sfx = " /EI" if res["sym"] else ""
    thv, dv = pw_at(th, xp, "R"), pw_at(dl, xp, "R")
    for key, ttl, col in (("theta", "θ", RED), ("delta", "Δ", BLUE)):
        fg = go.Figure(F[key])
        fg.add_vline(x=xp, line_color="#ff7f0e", line_width=2)
        st.plotly_chart(fg, **STRETCH, key=f"f_{key}")
    mc = st.columns(4)
    mc[0].metric("Slope θ (rad)", pg(thv) + sfx)
    mc[1].metric("Slope θ (deg)", pg(thv * 180 / np.pi) + sfx)
    mc[2].metric(f"Deflection Δ ({U['small']})", pg(dv * U["f"]) + sfx)
    if U["small"] != U["big"]:
        mc[3].metric(f"Deflection Δ ({U['big']})", pg(dv) + sfx)
    st.caption("Sign: +θ = counter-clockwise (rising to the right); +Δ = upward. Negative Δ means downward deflection.")
    st.markdown("---")
    st.markdown("### Step-by-step solution")
    render_blocks(res["blocks"])

    st.markdown("---")
    st.markdown("### Download")
    title = "Conjugate Beam Solution Report"
    figs = [("Real beam", F["real"]), ("Conjugate beam", F["conj"]), ("Slope θ(x)", F["theta"]), ("Deflection Δ(x)", F["delta"])]
    if m == "A":
        figs.insert(0, ("Moment diagram by parts", F["parts"]))
    allb = res["blocks"] + res["vm_blocks"]
    d1, d2 = st.columns(2)
    d1.download_button("📄 Download Solution Report (.html)", build_html(allb, figs + [("Shear V(x)", F["V"]), ("Moment M(x)", F["M"])], title),
                       file_name="conjugate_beam_report.html", mime="text/html", **STRETCH)
    d2.download_button("📄 Download Solution Report (.txt)", build_txt(allb, title), file_name="conjugate_beam_report.txt",
                       mime="text/plain", **STRETCH)

    st.markdown("---")
    card("<b>Would you like us to show the Shear and Moment Diagram of this beam?</b>")
    yb, nb = st.columns(2)
    if yb.button("Yes, Show V & M Diagrams", type="primary", **STRETCH):
        st.session_state.show_vm = True
    if nb.button("No, Thanks", **STRETCH):
        st.session_state.show_vm = False
    if st.session_state.get("show_vm"):
        st.plotly_chart(F["V"], **STRETCH, key="f_V")
        st.plotly_chart(F["M"], **STRETCH, key="f_M")
        render_blocks(res["vm_blocks"])
    elif st.session_state.get("show_vm") is False:
        st.info("No problem – you can ask for them any time.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
if "step" not in st.session_state:
    st.session_state.step = 1
if "beam" not in st.session_state:
    st.session_state.beam = preset_beam(1)
    st.session_state.unit_sel = st.session_state.beam["unit"]

[screen1, screen1, screen2, screen3, screen4][st.session_state.step]()
