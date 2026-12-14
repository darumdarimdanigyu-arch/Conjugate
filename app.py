"""Conjugate Beam Method Solver — Streamlit + Plotly + SymPy.
Units: kN, m, kN·m.  Loads: downward positive.  Point moment M0: clockwise positive.
Sign convention for results: M sagging +, θ counter-clockwise +, Δ upward + (negative = downward).
"""
import numpy as np, pandas as pd, sympy as sp, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Conjugate Beam Solver", page_icon="🏗️", layout="wide")
x, s = sp.symbols("x s")
EI = sp.Symbol("EI", positive=True)
R = lambda v: sp.nsimplify(v, rational=True)
T = lambda e: sp.latex(e).replace("Rc", "R^{*}").replace("Mc", "M^{*}")
TOL = 1e-9
SUP_R = {"Pin": 2, "Roller": 1, "Fixed": 3, "Guided": 2, "Internal Hinge": 0, "Free Overhang": 0}
LP, LU, LT_, LM = "Point Load P", "UDL w", "Triangular/Trapezoidal w1→w2", "Point Moment M0"
MK = {"Pin": "triangle-up", "Roller": "circle", "Fixed": "square", "Guided": "diamond",
      "Internal Hinge": "circle", "Free": "x"}


# ───────────────────────── statics + conjugate engine ─────────────────────────
class Unstable(Exception): pass


def sect(F, Mo, D, xm, X):
    """Bending moment at X from everything located left of xm.
    F: (x, upward force) · Mo: (x, CCW moment) · D: (a, b, upward intensity f(s))."""
    e = sp.Integer(0)
    for xi, f in F:
        if xi < xm: e += f * (X - R(xi))
    for xi, m in Mo:
        if xi < xm: e -= m
    for a, b, f in D:
        if a < xm: e += sp.integrate(f * (X - s), (s, R(a), R(b) if xm >= b else X))
    return e


def lin_solve(eqs, unk):
    if not unk or len(unk) != len(eqs): raise Unstable()
    sol = sp.solve(eqs, unk, dict=True)
    if not sol or any(u not in sol[0] or sol[0][u].free_symbols & set(unk) for u in unk): raise Unstable()
    return sol[0]


def fy(F, D): return sum(f for _, f in F) + sum(sp.integrate(f, (s, R(a), R(b))) for a, b, f in D)


def solve_real(P):
    L = P["L"]; F, Mo, unk, H, D = [], [], [], [], []
    for t, xs in P["sup"]:
        n = f"{xs:g}"
        if t in ("Pin", "Roller", "Fixed"): u = sp.Symbol(f"R_{n}"); unk.append(u); F.append((xs, u))
        if t in ("Fixed", "Guided"): u = sp.Symbol(f"M_{n}"); unk.append(u); Mo.append((xs, u))
        if t == "Internal Hinge": H.append(xs)
    for l in P["loads"]:
        if l["t"] == "P": F.append((l["x"], -R(l["v"])))
        elif l["t"] == "M": Mo.append((l["x"], -R(l["v"])))
        else:
            a, b, w1, w2 = R(l["a"]), R(l["b"]), R(l["w1"]), R(l["w2"])
            D.append((l["a"], l["b"], -(w1 + (w2 - w1) * (s - a) / (b - a))))
    eqs = [(r"\sum F_y=0", fy(F, D)), (r"\sum M_{x=L}=0\ (\circlearrowleft +)", sect(F, Mo, D, L + 1, R(L)))]
    eqs += [(rf"M(x={h:g})=0\ \text{{(hinge)}}", sect(F, Mo, D, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for a, b in zip(P["bp"][:-1], P["bp"][1:]):
        M = sp.expand(sect(F, Mo, D, (a + b) / 2, x)); k = zk(P, (a + b) / 2)
        pcs.append(dict(a=a, b=b, k=k, M=M, V=sp.diff(M, x), w=M / (R(k) * EI)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs, F=F, Mo=Mo, D=D)


def solve_conj(P, real, parts=None):
    L = P["L"]; D = [(p["a"], p["b"], p["w"].subs(x, s)) for p in real["pieces"]]
    F, Mo, unk, H, tab, mk = [], [], [], [], [], []
    for e in (0.0, L):
        ts = [t for t, xs in P["sup"] if abs(xs - e) < TOL and t in ("Pin", "Roller", "Fixed", "Guided")]
        t = ts[0] if ts else None; n = f"{e:g}"
        if t in ("Pin", "Roller"):
            u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((e, u)); mk.append((e, "Pin"))
            c, why = "Pin / roller (end)", "Δ = 0 ⇒ M* = 0;  θ ≠ 0 ⇒ V* ≠ 0"
        elif t == "Fixed":
            mk.append((e, "Free")); c, why = "Free end", "θ = 0, Δ = 0 ⇒ V* = 0, M* = 0"
        elif t == "Guided":
            u = sp.Symbol(f"Mc_{n}"); unk.append(u); Mo.append((e, u)); mk.append((e, "Guided"))
            c, why = "Guided (slider) end", "θ = 0 ⇒ V* = 0;  Δ ≠ 0 ⇒ M* ≠ 0"
        else:
            ur, um = sp.Symbol(f"Rc_{n}"), sp.Symbol(f"Mc_{n}"); unk += [ur, um]
            F.append((e, ur)); Mo.append((e, um)); mk.append((e, "Fixed"))
            c, why = "Fixed end", "free end: θ ≠ 0, Δ ≠ 0 ⇒ V* ≠ 0, M* ≠ 0"
        tab.append((t or "Free end", f"{e:g}", c, why))
    for t, xs in P["sup"]:
        if TOL < xs < L - TOL:
            n = f"{xs:g}"
            if t in ("Pin", "Roller"):
                H.append(xs); mk.append((xs, "Internal Hinge"))
                tab.append((t, n, "Internal hinge", "Δ = 0 ⇒ M* = 0;  θ continuous ⇒ V* continuous"))
            elif t == "Internal Hinge":
                u = sp.Symbol(f"Rc_{n}"); unk.append(u); F.append((xs, u)); mk.append((xs, "Roller"))
                tab.append((t, n, "Interior roller", "θ jumps ⇒ V* jumps;  Δ continuous ⇒ M* continuous"))
    Dp = D if parts is None else [(q["p"], q["q"], q["f"]) for q in parts]
    Fe, De = (F, D) if parts is None else (F + [(q["xb"], q["A"]) for q in parts], [])
    eqs = [(r"\sum F_y^{*}=0", fy(Fe, De)), (r"\sum M^{*}_{x=L}=0\ (\circlearrowleft +)", sect(Fe, Mo, De, L + 1, R(L)))]
    eqs += [(rf"M^{{*}}(x={h:g})=0", sect(Fe, Mo, De, h - 1e-9, R(h))) for h in H]
    sol = lin_solve([e for _, e in eqs], unk)
    F = [(a, f.subs(sol)) for a, f in F]; Mo = [(a, m.subs(sol)) for a, m in Mo]
    pcs = []
    for p in real["pieces"]:
        Ms = sp.expand(sect(F, Mo, Dp, (p["a"] + p["b"]) / 2, x))
        pcs.append(dict(a=p["a"], b=p["b"], w=p["w"], de=Ms, th=sp.diff(Ms, x)))
    return dict(unk=unk, sol=sol, eqs=eqs, pieces=pcs, tab=tab, marks=mk)


# ───────────────────────── plotting ─────────────────────────
def curve(pcs, key, EIv, n=50):
    X, Y = [], []
    for p in pcs:
        xs = np.linspace(p["a"], p["b"], n)
        f = sp.lambdify(x, sp.sympify(p[key]).subs(EI, EIv), "numpy")
        X += list(xs); Y += list(np.broadcast_to(np.asarray(f(xs), dtype=float), xs.shape))
    return X, Y


def val(pcs, key, xe, EIv):
    for p in pcs:
        if p["a"] - 1e-9 <= xe <= p["b"] + 1e-9: return float(sp.N(sp.sympify(p[key]).subs({x: xe, EI: EIv})))


def draw_real(fig, row, P):
    A = dict(row=row, col=1); L = P["L"]
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(width=7, color="#444"),
                             hoverinfo="skip", showlegend=False), **A)
    if len(P["zones"]) > 1:
        for a, b, k in P["zones"]:
            fig.add_annotation(x=(a + b) / 2, y=-0.8, text=f"EI × {k:g}", showarrow=False, **A)
            if b < L - TOL: fig.add_vline(x=b, line_dash="dot", line_color="#999", **A)
    for t, xs in P["sup"]:
        if t == "Free Overhang": continue
        hinge = t == "Internal Hinge"
        fig.add_trace(go.Scatter(x=[xs], y=[0 if t in ("Fixed", "Internal Hinge") else -0.12], mode="markers+text",
                                 marker=dict(symbol=MK[t], size=12 if hinge else 20, color="white" if hinge else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")),
                                 text=[t], textposition="bottom center", hoverinfo="skip", showlegend=False), **A)
    wm = max([abs(l[k]) for l in P["loads"] if l["t"] in "UT" for k in ("w1", "w2")] + [1e-9])
    for l in P["loads"]:
        if l["t"] == "P":
            g = 1 if l["v"] >= 0 else -1
            fig.add_annotation(x=l["x"], y=0.05 * g, ax=0, ay=-55 * g, axref="pixel", ayref="pixel", showarrow=True,
                               arrowhead=2, arrowwidth=2, arrowcolor="crimson", text=f"{abs(l['v']):g} kN",
                               font=dict(color="crimson"), **A)
        elif l["t"] == "M":
            fig.add_annotation(x=l["x"], y=0.55, text=("↻ " if l["v"] > 0 else "↺ ") + f"{abs(l['v']):g} kN·m",
                               showarrow=False, font=dict(color="purple", size=14), **A)
        else:
            h1, h2 = l["w1"] / wm, l["w2"] / wm
            fig.add_trace(go.Scatter(x=[l["a"], l["a"], l["b"], l["b"]], y=[0, h1, h2, 0], fill="toself", mode="lines",
                                     line=dict(color="crimson", width=1), fillcolor="rgba(220,20,60,0.2)",
                                     hoverinfo="skip", showlegend=False), **A)
            txt = f"{l['w1']:g} kN/m" if l["t"] == "U" else f"{l['w1']:g} → {l['w2']:g} kN/m"
            fig.add_annotation(x=(l["a"] + l["b"]) / 2, y=max(h1, h2, 0) + 0.18, text=txt, showarrow=False,
                               font=dict(color="crimson"), **A)
    fig.update_yaxes(visible=False, range=[-1.4, 2.1], **A)


def beam_fig(P):
    fig = make_subplots(rows=1, cols=1); draw_real(fig, 1, P)
    fig.update_layout(height=320, margin=dict(t=30, b=10, l=10, r=10), title="Real beam")
    fig.update_xaxes(title="x (m)", range=[-0.05 * P["L"], 1.05 * P["L"]])
    return fig


def line(fig, row, X, Y, name, color, fill=True):
    fig.add_trace(go.Scatter(x=X, y=Y, name=name, line=dict(color=color), fill="tozeroy" if fill else None,
                             showlegend=False), row=row, col=1)


def aligned(P, real, conj, EIv, xs):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[.2, .27, .27, .26],
                        subplot_titles=("Real beam", "Conjugate beam loaded with M/EI", "Slope  θ(x) = V*(x)  [rad]",
                                        "Deflection  Δ(x) = M*(x)  [m, + up]"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "w", EIv); line(fig, 2, X, Y, "M/EI", "teal")
    fig.add_trace(go.Scatter(x=[0, P["L"]], y=[0, 0], mode="lines", line=dict(width=4, color="#444"),
                             showlegend=False, hoverinfo="skip"), row=2, col=1)
    for xm_, nm in conj["marks"]:
        fig.add_trace(go.Scatter(x=[xm_], y=[0], mode="markers+text", text=[nm], textposition="top center",
                                 marker=dict(symbol=MK[nm], size=14, color="white" if nm == "Internal Hinge" else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), showlegend=False,
                                 hoverinfo="skip"), row=2, col=1)
    X, Y = curve(conj["pieces"], "th", EIv); line(fig, 3, X, Y, "θ", "darkorange")
    X, Y = curve(conj["pieces"], "de", EIv); line(fig, 4, X, Y, "Δ", "royalblue")
    for r, k in ((3, "th"), (4, "de")):
        fig.add_trace(go.Scatter(x=[xs], y=[val(conj["pieces"], k, xs, EIv)], mode="markers",
                                 marker=dict(color="red", size=10), showlegend=False), row=r, col=1)
    for r in range(1, 5): fig.add_vline(x=xs, line_dash="dash", line_color="red", row=r, col=1)
    fig.update_xaxes(title="x (m)", row=4, col=1)
    fig.update_layout(height=980, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def sm_fig(P, real):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.25, .375, .375],
                        subplot_titles=("Real beam", "Shear force V(x) [kN]", "Bending moment M(x) [kN·m] (sagging +)"))
    draw_real(fig, 1, P)
    X, Y = curve(real["pieces"], "V", 1); line(fig, 2, X, Y, "V", "seagreen")
    X, Y = curve(real["pieces"], "M", 1); line(fig, 3, X, Y, "M", "firebrick")
    fig.update_xaxes(title="x (m)", row=3, col=1)
    fig.update_layout(height=820, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


# ───────────────────────── solution write-up ─────────────────────────
def pieces_latex(pcs, key, name):
    for p in pcs: st.latex(rf"{name}(x)={T(p[key])},\qquad {p['a']:g}\le x\le {p['b']:g}")


def eqs_latex(eqs, sol, unk):
    for lab, e in eqs: st.latex(rf"{lab}:\quad {T(sp.Eq(sp.expand(e), 0))}")
    st.markdown("**Solving the equations:**")
    for u in unk: st.latex(rf"{T(u)}={T(sp.simplify(sol[u]))}")


def solution(P, real, conj, parts=None, xr=None):
    L = P["L"]
    st.header("Step-by-Step Solution")
    st.subheader("Step 1 — Given data")
    st.latex(rf"L={L:g}\ \text{{{U['L']}}}")
    for a, b, k in P["zones"]: st.latex(rf"EI_{{[{a:g},{b:g}]}}={k:g}\,EI")
    for t, xs in P["sup"]: st.latex(rf"\text{{{t}}}\ \text{{at}}\ x={xs:g}\ \text{{{U['L']}}}")
    for l in P["loads"]:
        if l["t"] == "P": st.latex(rf"P={l['v']:g}\,\text{{{U['F']} at }}x={l['x']:g}\,\text{{{U['L']}}}")
        elif l["t"] == "M": st.latex(rf"M_0={l['v']:g}\,\text{{{U['M']} (clockwise +) at }}x={l['x']:g}\,\text{{{U['L']}}}")
        else: st.latex(rf"w:\ {l['w1']:g}\to{l['w2']:g}\,\text{{{U['w']} on }}[{l['a']:g},{l['b']:g}]")

    st.subheader("Step 2 — Real-beam reactions (statics)")
    st.latex(r"r=\sum(\text{reaction components}),\quad \text{equations}=3+c")
    eqs_latex(real["eqs"], real["sol"], real["unk"])

    st.subheader("Step 3 — Bending moment M(x) of the real beam")
    st.latex(r"M(x)=\sum R_i\,(x-x_i)-\sum P_j\,(x-x_j)-\int_0^x w(s)(x-s)\,ds+\sum M_{0}-\sum M_{r}")
    pieces_latex(real["pieces"], "M", "M")

    st.subheader("Step 4 — Real supports → conjugate supports")
    st.info("Rule: if the real support allows a slope, the conjugate support develops a shear; if it allows a displacement, the conjugate support develops a moment.")
    st.table(pd.DataFrame([(f"{stl(P, float(r_[1]))} → {stl(P, float(r_[1]))}′",) + tuple(r_) for r_ in conj["tab"]], columns=["Station", "Real support", "x", "Conjugate support", "Reason"]))
    st.latex(r"\theta(x)=V^{*}(x),\qquad \Delta(x)=M^{*}(x),\qquad w^{*}(x)=\frac{M(x)}{EI}\ (\text{upward if }M>0)")

    st.subheader("Step 5 — Conjugate (M/EI) loading")
    if parts: parts_block(parts, xr)
    for p in real["pieces"]:
        st.latex(rf"w^{{*}}(x)=\frac{{M(x)}}{{{p['k']:g}\,EI}}={T(p['w'])},\qquad {p['a']:g}\le x\le {p['b']:g}")

    st.subheader("Step 6 — Conjugate-beam equilibrium")
    eqs_latex(conj["eqs"], conj["sol"], conj["unk"])

    st.subheader("Step 7 — Integration: θ(x) = V*(x) and Δ(x) = M*(x)")
    st.latex(r"V^{*}(x)=V^{*}(a)+\int_a^x w^{*}(s)\,ds,\qquad M^{*}(x)=M^{*}(a)+\int_a^x V^{*}(s)\,ds")
    for p in conj["pieces"]:
        a, b = p["a"], p["b"]; st.markdown(f"**Segment {a:g} ≤ x ≤ {b:g} m**")
        th0, de0 = p["th"].subs(x, a), p["de"].subs(x, a)
        st.latex(rf"\theta(x)=\underbrace{{{T(th0)}}}_{{\theta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['w'].subs(x, s))}\right)ds={T(p['th'])}")
        st.latex(rf"\Delta(x)=\underbrace{{{T(de0)}}}_{{\Delta({a:g})}}+\int_{{{a:g}}}^{{x}}\left({T(p['th'].subs(x, s))}\right)ds={T(p['de'])}")

    st.subheader("Step 8 — Slope and deflection at key points")
    pcs = conj["pieces"]
    for i, bp in enumerate(P["bp"]):
        p = pcs[max(i - 1, 0)] if i == len(P["bp"]) - 1 or i > 0 else pcs[0]
        st.latex(rf"x={bp:g}:\quad \theta={T(sp.simplify(p['th'].subs(x, bp)))},\qquad \Delta={T(sp.simplify(p['de'].subs(x, bp)))}")
    st.caption("Values at a hinge are the left-hand limit (θ jumps at a real internal hinge). Δ < 0 means downward.")


# ───────────────────────── units / state / presets ─────────────────────────
_k, _ft = 4.4482216, 0.3048
UNITS = {
    "SI Metric (kN, m)": dict(L="m", F="kN", w="kN/m", M="kN·m", EI="kN·m²", E="GPa", I="mm⁴", fL=1, fF=1, fw=1, fM=1,
                              fEI=1, fE=1e6, fI=1e-12, d1="mm", d1f=1e3, d2="m", d2f=1),
    "SI Small (N, mm)": dict(L="mm", F="N", w="N/mm", M="N·mm", EI="N·mm²", E="MPa", I="mm⁴", fL=1e-3, fF=1e-3, fw=1,
                             fM=1e-6, fEI=1e-9, fE=1e3, fI=1e-12, d1="mm", d1f=1e3, d2="m", d2f=1),
    "US Customary (kips, ft)": dict(L="ft", F="kips", w="kips/ft", M="kip·ft", EI="kip·ft²", E="ksi", I="in⁴", fL=_ft,
                                    fF=_k, fw=_k / _ft, fM=_k * _ft, fEI=_k * _ft ** 2, fE=6894.757, fI=.0254 ** 4,
                                    d1="in", d1f=1 / .0254, d2="ft", d2f=1 / _ft),
}
BAN = ("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
       "The Conjugate Beam Method only applies to statically determinate beams.")
ss = st.session_state
zk = lambda sp_, xm: next(k for a, b, k in sp_["zones"] if a - 1e-9 <= xm <= b + 1e-9)


def nid(): ss.uid += 1; return ss.uid
def goto(n): ss.step = n; ss.show_sm = None


PRESETS = {
    "Simply Supported Beam": dict(L=6.0, z=[(0, 6, 1)], s=[("Pin", 0.0), ("Roller", 6.0)],
                                  l=[dict(t="U", a=0.0, b=6.0, w1=10.0, w2=10.0), dict(t="P", x=2.0, v=15.0)]),
    "Overhang + Interior Roller": dict(L=10.0, z=[(0, 10, 1)], s=[("Pin", 0.0), ("Roller", 6.0)],
                                       l=[dict(t="U", a=0.0, b=6.0, w1=8.0, w2=8.0), dict(t="P", x=10.0, v=10.0)]),
    "Cantilever (Point Load + UDL)": dict(L=5.0, z=[(0, 5, 1)], s=[("Fixed", 0.0)],
                                          l=[dict(t="U", a=0.0, b=5.0, w1=6.0, w2=6.0), dict(t="P", x=5.0, v=12.0)]),
    "Indeterminate Continuous Beam": dict(L=10.0, z=[(0, 10, 1)], s=[("Pin", 0.0), ("Roller", 5.0), ("Roller", 10.0)],
                                          l=[dict(t="U", a=0.0, b=10.0, w1=10.0, w2=10.0)]),
}


def set_preset(name):
    P = PRESETS[name]; ss.ver += 1
    ss.cfg = dict(L=P["L"], sym=False, sepEI=False, EI=50000.0, E=2e8, I=2.5e-4, var=len(P["z"]) > 1,
                  zones=[dict(id=nid(), a=float(a), b=float(b), k=float(k)) for a, b, k in P["z"]],
                  sup=[dict(id=nid(), t=t, x=xx) for t, xx in P["s"]],
                  loads=[dict(id=nid(), **l) for l in P["l"]])


if "cfg" not in ss:
    ss.step, ss.uid, ss.ver, ss.show_sm, ss.unit = 1, 0, 0, None, list(UNITS)[0]
    set_preset("Simply Supported Beam")
U = UNITS[ss.unit]


def build_spec():
    c = ss.cfg; L = float(c["L"])
    if L <= 0: raise ValueError("Beam length must be positive.")
    sup = []
    for q in c["sup"]:
        t, xs = q["t"], min(max(q["x"], 0.0), L)
        if t in ("Fixed", "Guided") and TOL < xs < L - TOL: raise ValueError("Fixed / Guided supports are only allowed at the beam ends.")
        if t == "Internal Hinge" and not TOL < xs < L - TOL: raise ValueError("An internal hinge must be strictly inside the span.")
        sup.append((t, xs))
    sup.sort(key=lambda q: q[1]); loads = []
    for l in c["loads"]:
        t = l["t"]
        if t in "PM":
            if l["x"] > L + TOL: raise ValueError("A load is placed beyond the beam length.")
            loads.append(dict(t=t, x=l["x"], v=l["v"]))
        else:
            if not 0 <= l["a"] < l["b"] <= L + TOL: raise ValueError("Distributed loads need 0 ≤ x₁ < x₂ ≤ L.")
            loads.append(dict(t=t, a=l["a"], b=min(l["b"], L), w1=l["w1"], w2=l["w1"] if t == "U" else l["w2"]))
    zones = [(0.0, L, 1.0)]
    if c["var"]:
        zones = [(q["a"], q["b"], q["k"]) for q in sorted(c["zones"], key=lambda q: q["a"])]
        if not zones or abs(zones[0][0]) > 1e-6 or abs(zones[-1][1] - L) > 1e-6 or any(abs(zones[i][1] - zones[i + 1][0]) > 1e-6 for i in range(len(zones) - 1)) or any(k <= 0 for *_, k in zones):
            raise ValueError("EI zones must be contiguous from 0 to L, with multiplier k > 0.")
    pts = {0.0, L} | {xs for _, xs in sup} | {e for a, b, _ in zones for e in (a, b)}
    for l in loads: pts |= {l["x"]} if l["t"] in "PM" else {l["a"], l["b"]}
    return dict(L=L, sup=sup, loads=loads, zones=zones, bp=sorted({round(p, 9) for p in pts}))


ei_si = lambda: ss.cfg["E"] * ss.cfg["I"] if ss.cfg["sepEI"] else ss.cfg["EI"]


# ───────────────────────── drawing (unit-aware) ─────────────────────────
def xt(fig, P, row):
    tv = list(np.linspace(0, P["L"], 7))
    fig.update_xaxes(tickvals=tv, ticktext=[f"{v / U['fL']:.4g}" for v in tv], range=[-.03 * P["L"], 1.03 * P["L"]])
    fig.update_xaxes(title_text=f"x ({U['L']})", row=row, col=1)


def draw_real(fig, row, P):
    A = dict(row=row, col=1); L = P["L"]; fl = U["fL"]
    for a, b, k in P["zones"]:
        fig.add_trace(go.Scatter(x=[a, b], y=[0, 0], mode="lines", line=dict(width=min(4 + 4 * k, 26), color="#444"),
                                 hoverinfo="skip", showlegend=False), **A)
        if len(P["zones"]) > 1:
            fig.add_annotation(x=(a + b) / 2, y=-0.55, text=f"<b>{k:g}EI</b>", showarrow=False, font=dict(color="#555"), **A)
    for t, xs in P["sup"]:
        if t == "Free Overhang": continue
        h = t == "Internal Hinge"
        fig.add_trace(go.Scatter(x=[xs], y=[0 if t in ("Fixed", "Internal Hinge") else -0.12], mode="markers+text",
                                 marker=dict(symbol=MK[t], size=12 if h else 20, color="white" if h else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), text=[f"{stl(P, xs)}: {t}"], textposition="bottom center",
                                 hoverinfo="skip", showlegend=False), **A)
    for i_, xb_ in enumerate(P["bp"]):
        fig.add_annotation(x=xb_, y=0.3, text=f"<b>{chr(65 + i_)}</b>", showarrow=False, font=dict(size=13, color="#1f4e79"), **A)
    ps = sorted({0.0, L} | {xs for t, xs in P["sup"] if t != "Free Overhang"})
    for x1, x2 in zip(ps[:-1], ps[1:]):
        fig.add_trace(go.Scatter(x=[x1, x2], y=[-1.15, -1.15], mode="lines+markers", line=dict(color="#888", width=1),
                                 marker=dict(symbol="line-ns", size=10, color="#888"), hoverinfo="skip", showlegend=False), **A)
        fig.add_annotation(x=(x1 + x2) / 2, y=-1.15, yshift=10, text=f"{(x2 - x1) / fl:.4g} {U['L']}", showarrow=False,
                           font=dict(size=11, color="#666"), **A)
    wm = max([abs(l[k]) for l in P["loads"] if l["t"] in "UT" for k in ("w1", "w2")] + [1e-9])
    for l in P["loads"]:
        if l["t"] == "P":
            g = 1 if l["v"] >= 0 else -1
            fig.add_annotation(x=l["x"], y=0.05 * g, ax=0, ay=-55 * g, axref="pixel", ayref="pixel", showarrow=True,
                               arrowhead=2, arrowwidth=2, arrowcolor="crimson", text=f"{abs(l['v']) / U['fF']:.4g} {U['F']}",
                               font=dict(color="crimson"), **A)
        elif l["t"] == "M":
            fig.add_annotation(x=l["x"], y=0.55, text=("↻ " if l["v"] > 0 else "↺ ") + f"{abs(l['v']) / U['fM']:.4g} {U['M']}",
                               showarrow=False, font=dict(color="purple", size=14), **A)
        else:
            h1, h2 = l["w1"] / wm, l["w2"] / wm
            fig.add_trace(go.Scatter(x=[l["a"], l["a"], l["b"], l["b"]], y=[0, h1, h2, 0], fill="toself", mode="lines",
                                     line=dict(color="crimson", width=1), fillcolor="rgba(220,20,60,0.2)",
                                     hoverinfo="skip", showlegend=False), **A)
            n = len(np.arange(l["a"], l["b"], max((l["b"] - l["a"]) / 8, 1e-9)))
            for xa in np.linspace(l["a"], l["b"], max(n, 3)):
                hh = np.interp(xa, [l["a"], l["b"]], [h1, h2])
                if abs(hh) > 0.05:
                    fig.add_annotation(x=xa, y=0.04 * np.sign(hh), ax=0, ay=-abs(hh) * 40 * np.sign(hh), axref="pixel", ayref="pixel",
                                       showarrow=True, arrowhead=2, arrowwidth=1, arrowcolor="crimson", text="", **A)
            txt = f"{l['w1'] / U['fw']:.4g} {U['w']}" if l["t"] == "U" else f"{l['w1'] / U['fw']:.4g} → {l['w2'] / U['fw']:.4g} {U['w']}"
            fig.add_annotation(x=(l["a"] + l["b"]) / 2, y=max(h1, h2, 0) + 0.18, text=txt, showarrow=False, font=dict(color="crimson"), **A)
    fig.update_yaxes(visible=False, range=[-1.5, 2.1], **A)


def beam_fig(P):
    fig = make_subplots(rows=1, cols=1); draw_real(fig, 1, P); xt(fig, P, 1)
    fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10), title="Real beam")
    return fig


def aligned2(P, real, conj, EIv, sym, xs, parts=None):
    ds, du = (1, "× 1/EI [SI]") if sym else (U["d1f"], U["d1"])
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[.2, .27, .27, .26],
                        subplot_titles=("① Real beam", "② Conjugate beam loaded with M/EI",
                                        "③ Slope θ(x) = V*(x)  " + ("[× 1/EI]" if sym else "[rad]"), f"④ Deflection Δ(x) = M*(x)  [{du}, + up]"))
    draw_real(fig, 1, P)
    if parts:
        for i, q in enumerate(parts, 1):
            xx = np.linspace(float(q["p"]), float(q["q"]), 30); ff = sp.lambdify(s, q["f"].subs(EI, EIv), "numpy")
            yy = np.broadcast_to(np.asarray(ff(xx), dtype=float), xx.shape)
            fig.add_trace(go.Scatter(x=xx, y=yy, fill="tozeroy", mode="lines", line=dict(width=1, color="#2a9d8f" if float(q["A"].subs(EI, EIv)) > 0 else "#e76f51"),
                                     showlegend=False, hovertemplate=f"Part {i}: {q['lab']}<br>x=%{{x:.4g}}<br>M/EI=%{{y:.4g}}<extra></extra>"), row=2, col=1)
            fig.add_annotation(x=float(q["xb"]), y=float(yy[np.argmax(abs(yy))]), text=f"<b>{i}</b>", showarrow=False, row=2, col=1)
    else:
        X, Y = curve(real["pieces"], "w", EIv); line(fig, 2, X, Y, "M/EI", "teal")
    fig.add_trace(go.Scatter(x=[0, P["L"]], y=[0, 0], mode="lines", line=dict(width=4, color="#444"), showlegend=False, hoverinfo="skip"), row=2, col=1)
    for xm_, nm in conj["marks"]:
        fig.add_trace(go.Scatter(x=[xm_], y=[0], mode="markers+text", text=[nm], textposition="top center",
                                 marker=dict(symbol=MK[nm], size=14, color="white" if nm == "Internal Hinge" else "#1f77b4",
                                             line=dict(width=2, color="#1f77b4")), showlegend=False, hoverinfo="skip"), row=2, col=1)
    X, Y = curve(conj["pieces"], "th", EIv); line(fig, 3, X, Y, "θ", "darkorange")
    X, Y = curve(conj["pieces"], "de", EIv); line(fig, 4, X, [y * ds for y in Y], "Δ", "royalblue")
    for r, k, sc in ((3, "th", 1), (4, "de", ds)):
        fig.add_trace(go.Scatter(x=[xs], y=[val(conj["pieces"], k, xs, EIv) * sc], mode="markers", marker=dict(color="red", size=10), showlegend=False), row=r, col=1)
    for r in range(1, 5): fig.add_vline(x=xs, line_dash="dash", line_color="red", row=r, col=1)
    xt(fig, P, 4); fig.update_layout(height=1000, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


def sm_fig2(P, real):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[.25, .375, .375],
                        subplot_titles=("Real beam", f"Shear force V(x) [{U['F']}]", f"Bending moment M(x) [{U['M']}] (sagging +)"))
    draw_real(fig, 1, P)
    for r, key, fc, col, un in ((2, "V", U["fF"], "seagreen", U["F"]), (3, "M", U["fM"], "firebrick", U["M"])):
        X, Y = curve(real["pieces"], key, 1); Y = [y / fc for y in Y]; line(fig, r, X, Y, key, col); seen = set()
        for i in (int(np.argmax(Y)), int(np.argmin(Y))):
            if abs(Y[i]) > 1e-9 and (round(X[i], 6), round(Y[i], 6)) not in seen:
                seen.add((round(X[i], 6), round(Y[i], 6)))
                fig.add_trace(go.Scatter(x=[X[i]], y=[Y[i]], mode="markers+text", text=[f"{Y[i]:.4g} {un}"], textposition="top center",
                                         marker=dict(color=col, size=9), showlegend=False), row=r, col=1)
    xt(fig, P, 3); fig.update_layout(height=840, hovermode="x unified", margin=dict(t=40, b=30))
    return fig


pl = lambda e: str(sp.simplify(e)).replace("**", "^").replace("*", "·")


def make_parts(P, real, xr):
    """Moment diagram by parts: every load/reaction acts as a cantilever fixed at x_ref; cut at all breakpoints/EI steps."""
    raw = []

    def add(side, x0, n, c, lab):
        c = sp.simplify(c)
        if c != 0 and abs(x0 - xr) > TOL: raw.append(dict(side=side, x0=x0, n=n, c=c, lab=lab))
    for xi, f in real["F"]: add("L" if xi < xr else "R", xi, 1, f, f"Force at x={xi:g}")
    for xi, m in real["Mo"]: add("L" if xi < xr else "R", xi, 0, -m if xi < xr else m, f"Moment at x={xi:g}")
    for a, b, f in real["D"]:
        mf = sp.diff(f, s)
        for a2, b2, sd in ((a, min(b, xr), "L"), (max(a, xr), b, "R")):
            if b2 - a2 < TOL: continue
            fa, fb = f.subs(s, R(a2)), f.subs(s, R(b2))
            if sd == "L":
                add("L", a2, 2, fa / 2, f"Load from x={a2:g} (uniform part)"); add("L", a2, 3, mf / 6, f"Load from x={a2:g} (ramp part)")
                add("L", b2, 2, -fb / 2, f"Load cut-off at x={b2:g} (uniform)"); add("L", b2, 3, -mf / 6, f"Load cut-off at x={b2:g} (ramp)")
            else:
                add("R", b2, 2, fb / 2, f"Load from x={b2:g} (uniform part)"); add("R", b2, 3, -mf / 6, f"Load from x={b2:g} (ramp part)")
                add("R", a2, 2, -fa / 2, f"Load cut-off at x={a2:g} (uniform)"); add("R", a2, 3, mf / 6, f"Load cut-off at x={a2:g} (ramp)")
    parts = []
    for r in raw:
        lo, hi = (r["x0"], xr) if r["side"] == "L" else (xr, r["x0"])
        cp = {e for a_, b_, _ in P["zones"] for e in (a_, b_)} | {xs for t, xs in P["sup"] if t in ("Pin", "Roller")}   # only EI steps / conjugate hinges split a part
        cuts = sorted({lo, hi} | {b for b in cp if lo + TOL < b < hi - TOL})
        for p, q in zip(cuts[:-1], cuts[1:]):
            k = zk(P, (p + q) / 2)
            g = r["c"] * ((s - R(r["x0"])) if r["side"] == "L" else (R(r["x0"]) - s)) ** r["n"]
            f = g / (R(k) * EI)
            A = sp.simplify(sp.integrate(f, (s, R(p), R(q)))); xb = sp.simplify(sp.integrate(s * f, (s, R(p), R(q))) / A)
            parts.append(dict(r, p=p, q=q, k=k, f=f, A=A, xb=xb))
    return parts


def parts_block(parts, xr):
    st.latex(rf"x_{{ref}}={xr:g}\,\text{{m: loads on each side act as cantilevers fixed at }}x_{{ref}}")
    st.latex(r"A=\int w^{*}dx\ \Big(=\frac{b\,h}{n+1}\text{ for a spandrel measured from its vertex}\Big),\qquad \bar x=\frac{\int x\,w^{*}dx}{A}\ (\text{from }x=0)")
    rows = []
    for i, q in enumerate(parts, 1):
        b = q["q"] - q["p"]; h1, h2 = q["f"].subs(s, R(q["p"])), q["f"].subs(s, R(q["q"]))
        rows.append({"#": i, "Part": q["lab"], "Shape": SHAPE[q["n"]], "n": q["n"], "EI zone": f"{q['k']:g}EI", "x from": f"{q['p']:g}", "x to": f"{q['q']:g}", "b": f"{b:g}",
                     "M/EI at ends": f"{pl(h1)} → {pl(h2)}", "A": pl(q["A"]), "x̄": pl(q["xb"])})
        st.latex(rf"A_{{{i}}}={T(sp.Integral(q['f'], (s, R(q['p']), R(q['q']))))}={T(q['A'])},\qquad \bar x_{{{i}}}={T(q['xb'])}")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.latex(rf"\sum A_i={T(sp.simplify(sum(q['A'] for q in parts)))},\qquad \sum A_i\bar x_i={T(sp.simplify(sum(q['A'] * q['xb'] for q in parts)))}")


def report(P, real, conj, ei_txt, parts=None):
    from html import escape
    rows = [("h", "Conjugate Beam Solution Summary"), ("t", f"Units: {U['F']}, {U['L']}.  L = {P['L']:g} {U['L']};  {ei_txt}"), ("h", "Real-beam reactions")]
    rows += [("l", f"{u} = {pl(real['sol'][u])}") for u in real["unk"]]
    rows.append(("h", "Real bending moment M(x)"))
    rows += [("l", f"M(x) = {pl(p['M'])}    for {p['a']:g} <= x <= {p['b']:g}") for p in real["pieces"]]
    if parts:
        rows.append(("h", "Moment diagram by parts (area A, centroid x̄ from x = 0)"))
        rows += [("l", f"#{i} {q['lab']}: x {q['p']:g} to {q['q']:g}, n={q['n']}, A = {pl(q['A'])}, x̄ = {pl(q['xb'])}") for i, q in enumerate(parts, 1)]
    rows.append(("h", "Conjugate-beam reactions"))
    rows += [("l", f"{u} = {pl(conj['sol'][u])}") for u in conj["unk"]]
    rows.append(("h", "Slope  theta(x) = V*(x)"))
    rows += [("l", f"theta(x) = {pl(p['th'])}    for {p['a']:g} <= x <= {p['b']:g}") for p in conj["pieces"]]
    rows.append(("h", "Deflection  Delta(x) = M*(x)   (+ up)"))
    rows += [("l", f"Delta(x) = {pl(p['de'])}    for {p['a']:g} <= x <= {p['b']:g}") for p in conj["pieces"]]
    txt = "\n".join(f"\n== {s_} ==" if k == "h" else (s_ if k == "t" else "  " + s_) for k, s_ in rows)
    body = "".join(f"<h2>{escape(s_)}</h2>" if k == "h" else (f"<p>{escape(s_)}</p>" if k == "t" else f"<pre>{escape(s_)}</pre>") for k, s_ in rows)
    css = "body{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;color:#222}h1,h2{color:#1f4e79}h2{border-bottom:1px solid #ccc;padding-bottom:3px}pre{background:#f4f6f8;padding:8px;border-radius:6px;white-space:pre-wrap}"
    return txt, f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Conjugate Beam Solution</title><style>{css}</style></head><body>{body}</body></html>"


CCW, CW, UP, DN = r"\circlearrowleft", r"\circlearrowright", r"\uparrow", r"\downarrow"
stl = lambda P, x_: chr(65 + min(range(len(P["bp"])), key=lambda i: abs(P["bp"][i] - float(x_))))


def fmt(e, EIv, sym): return f"{float(sp.sympify(e).subs(EI, EIv)):.4g}" + ("/EI" if sym else "")


def conj_forces(conj):
    F, M = [], []
    for u in conj["unk"]:
        k, xx = str(u).split("_"); (F if k == "Rc" else M).append((float(xx), conj["sol"][u]))
    return F, M


def arrow(fig, xx, up, text, col, row=1, cl=1, color="#1f77b4"):
    fig.add_annotation(x=xx, y=0, ax=0, ay=45 if up else -45, axref="pixel", ayref="pixel", showarrow=True, arrowhead=2, arrowwidth=2,
                       arrowcolor=color, text=text, font=dict(color=color, size=11), row=row, col=cl)


def shape(fig, q, p_, q_, EIv, row=1, cl=1):
    xx = np.linspace(float(p_), float(q_), 30); ff = sp.lambdify(s, q["f"].subs(EI, EIv), "numpy")
    yy = np.broadcast_to(np.asarray(ff(xx), dtype=float), xx.shape)
    fig.add_trace(go.Scatter(x=xx, y=yy, fill="tozeroy", mode="lines", showlegend=False, hoverinfo="skip",
                             line=dict(width=1, color="#2a9d8f" if yy.sum() > 0 else "#e76f51")), row=row, col=cl)


def span_fbd(P, conj, parts, EIv, sym):
    L = P["L"]; hs = [xs for t, xs in P["sup"] if t in ("Pin", "Roller") and TOL < xs < L - TOL]
    cuts = [0.0] + hs + [L]; Hs = {h: sp.Symbol(f"V_{stl(P, h)}") for h in hs}
    Fx = [(float(str(u).split("_")[1]), u) for u in conj["unk"] if str(u).startswith("Rc")]
    Mx = [(float(str(u).split("_")[1]), u) for u in conj["unk"] if str(u).startswith("Mc")]
    st.markdown("Conjugate hinges at: " + (", ".join(f"{stl(P, h)}′" for h in hs) or "none — the conjugate beam is a single span."))
    nsp = len(cuts) - 1; eqs = []
    fig = make_subplots(rows=1, cols=nsp, subplot_titles=[f"Span {stl(P, a)}′{stl(P, b)}′" for a, b in zip(cuts[:-1], cuts[1:])])
    items = []
    for j, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]), 1):
        sg_ = [q for q in parts if q["p"] >= a - TOL and q["q"] <= b + TOL]
        Fs = [(xx, u) for xx, u in Fx if a - TOL <= xx <= b + TOL] + [(q["xb"], q["A"]) for q in sg_]
        Ms = [u for xx, u in Mx if a - TOL <= xx <= b + TOL]
        if a in Hs: Fs.append((a, Hs[a]))
        if b in Hs: Fs.append((b, -Hs[b]))
        e1 = sum(f for _, f in Fs); e2 = sum(f * (R(xx) - R(a)) for xx, f in Fs) + sum(Ms); eqs += [e1, e2]
        st.markdown(f"**Span {stl(P, a)}′{stl(P, b)}′**  (x = {a:.4g} → {b:.4g} {U['L']})")
        st.latex(rf"\sum F_y=0:\ {T(sp.Eq(sp.expand(e1), 0))}"); st.latex(rf"\sum M_{{{stl(P, a)}'}}=0:\ {T(sp.Eq(sp.expand(e2), 0))}")
        for q in sg_: shape(fig, q, q["p"], q["q"], EIv, 1, j)
        fig.add_trace(go.Scatter(x=[a, b], y=[0, 0], mode="lines", line=dict(width=4, color="#444"), showlegend=False, hoverinfo="skip"), row=1, col=j)
        items.append((j, a, b, Fx, Mx))
    unk = list(conj["unk"]) + list(Hs.values()); sol = sp.solve(eqs, unk, dict=True)
    if not sol: st.error("Span equilibrium could not be solved."); return
    sol = sol[0]
    for j, a, b, _, _ in items:
        for xx, u in Fx:
            if a - TOL <= xx <= b + TOL: arrow(fig, xx, float(sol[u].subs(EI, 1)) > 0, f"{str(u).replace('Rc', 'R*')} = {fmt(sol[u], EIv, sym)}", None, 1, j)
        for h, u in Hs.items():
            if abs(h - a) < TOL: arrow(fig, a, float(sol[u].subs(EI, 1)) > 0, f"{u} = {fmt(sol[u], EIv, sym)}", None, 1, j, "#9467bd")
            if abs(h - b) < TOL: arrow(fig, b, float(sol[u].subs(EI, 1)) < 0, f"{u} = {fmt(sol[u], EIv, sym)}", None, 1, j, "#9467bd")
    fig.update_layout(height=330, margin=dict(t=40, b=10)); fig.update_xaxes(range=None)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Span-by-span solution** (hinge shears V = θ at the hinge):")
    for u in unk: st.latex(rf"{T(u)}={T(sp.simplify(sol[u]))}")


SHAPE = {0: "Rectangle", 1: "Triangle", 2: "Parabolic spandrel (n = 2)", 3: "Cubic spandrel (n = 3)"}
FR = {0: "", 1: r"\frac{1}{2}", 2: r"\frac{1}{3}", 3: r"\frac{1}{4}"}
co = lambda e: sp.nsimplify(sp.simplify(sp.sympify(e) * EI), rational=True)          # coefficient of 1/EI
hl = lambda c: rf"\frac{{{T(c)}\,\text{{{U['M']}}}}}{{EI}}"


def sj(items):
    o = ""
    for sg, tx in items:
        if sg == 0: continue
        o += ("-" if sg < 0 else ("+" if o else "")) + tx
    return o or "0"


def to_user(P):
    r_ = lambda v, f: round(v / f, 9); Lf = lambda v: r_(v, U["fL"]); Q = dict(L=Lf(P["L"]), loads=[])
    Q["sup"] = [(t, Lf(xs)) for t, xs in P["sup"]]; Q["zones"] = [(Lf(a), Lf(b), k) for a, b, k in P["zones"]]
    for l in P["loads"]:
        if l["t"] == "P": Q["loads"].append(dict(t="P", x=Lf(l["x"]), v=r_(l["v"], U["fF"])))
        elif l["t"] == "M": Q["loads"].append(dict(t="M", x=Lf(l["x"]), v=r_(l["v"], U["fM"])))
        else: Q["loads"].append(dict(t=l["t"], a=Lf(l["a"]), b=Lf(l["b"]), w1=r_(l["w1"], U["fw"]), w2=r_(l["w2"], U["fw"])))
    Q["bp"] = sorted({round(Lf(b), 9) for b in P["bp"]}); return Q


def section_tb(P, conj, parts, EIu, sym):
    """Textbook sectioning: z_i by similar triangles, then M' = sum(area x centroid distance), V' = sum(areas)."""
    ul, uM, L = U["L"], U["M"], P["L"]
    opts = [f"Station {chr(65 + i)} (x = {xx:g} {ul})" for i, xx in enumerate(P["bp"])] + ["Custom x"]
    ch = st.selectbox("Where do you want θ and Δ?", opts)
    xt_ = st.number_input(f"Custom x ({ul})", 0.0, float(L), float(L) / 2, format="%g") if ch == "Custom x" else P["bp"][opts.index(ch)]
    F0, M0 = conj_forces(conj)
    Fl = [(xx, co(f)) for xx, f in F0 if xx < xt_ - TOL or (xt_ < TOL and xx <= TOL)]; Ml = [(xx, co(m)) for xx, m in M0 if xx < xt_ - TOL or (xt_ < TOL and xx <= TOL)]
    st.markdown(f"**Cut the conjugate beam at x = {xt_:g} {ul} and keep the left free body.**")
    for xx, c_ in Fl: st.latex(rf"R'_{{{stl(P, xx)}}}={hl(c_)}\ \ (\text{{conjugate reaction at }}x={xx:g})")
    for xx, c_ in Ml: st.latex(rf"M'_{{{stl(P, xx)}}}={T(c_)}\,\frac{{\text{{{uM}}}\cdot\text{{{ul}}}}}{{EI}}")
    rows, segs = [], []
    for i, q in enumerate(parts, 1):
        full = q["q"] <= xt_ + TOL
        if not full and not q["p"] < xt_ - TOL: continue
        x0, n, p_, q_, f = q["x0"], q["n"], q["p"], min(q["q"], xt_), q["f"]
        if not full and n > 0:
            ref = q["q"] if q["side"] == "L" else q["p"]; dref, dc = abs(ref - x0), abs(xt_ - x0); href = f.subs(s, R(ref))
            z = sp.simplify(href * (R(dc) / R(dref)) ** n); ex = "" if n == 1 else f"^{{{n}}}"
            st.markdown(f"Part {i} ({SHAPE[n]}) is cut by the section — similar triangles / ratio & proportion:")
            st.latex(rf"\frac{{{hl(co(href))}}}{{{dref:g}{ex}}}=\frac{{z_{{{i}}}}}{{{dc:g}{ex}}}\ \Rightarrow\ z_{{{i}}}={hl(co(z))}")
        hp, hq = co(f.subs(s, R(p_))), co(f.subs(s, R(q_))); dp, dq = abs(p_ - x0), abs(q_ - x0)
        far, near, hf, hn = (dq, dp, hq, hp) if dq >= dp else (dp, dq, hp, hq)
        Ar = sp.integrate(f, (s, R(p_), R(q_))); A = co(Ar); xb = sp.simplify(sp.integrate(s * f, (s, R(p_), R(q_))) / Ar); d = sp.nsimplify(R(xt_) - xb)
        if n == 0: at = rf"({T(abs(hf))})({T(R(q_) - R(p_))})"
        elif near < TOL: at = rf"{FR[n]}({T(abs(hf))})({T(R(far))})"
        else: at = rf"\frac{{1}}{{{n + 1}}}\left({T(abs(hf))}\cdot{T(R(far))}-{T(abs(hn))}\cdot{T(R(near))}\right)"
        rows.append((i, A, d, at)); segs.append((q, p_, q_))
        st.latex(rf"\text{{Part {i} — {SHAPE[n]}:}}\quad A_{{{i}}}={at}={T(A)}\,\frac{{\text{{{uM}}}\cdot\text{{{ul}}}}}{{EI}},\quad d_{{{i}}}={T(d)}\,\text{{{ul}}}\ \text{{(centroid to cut)}}")
    Vc = sum(c_ for _, c_ in Fl) + sum(A for _, A, _, _ in rows)
    Mc_ = sum(c_ * (R(xt_) - R(xx)) for xx, c_ in Fl) + sum(A * d for _, A, d, _ in rows) - sum(c_ for _, c_ in Ml)
    vi = [(sp.sign(c_), T(abs(c_))) for _, c_ in Fl] + [(sp.sign(A), at) for _, A, _, at in rows]
    mi = [(sp.sign(c_), rf"{T(abs(c_))}({T(R(xt_) - R(xx))})") for xx, c_ in Fl] + [(sp.sign(A), rf"{at}({T(d)})") for _, A, d, at in rows] + [(-sp.sign(c_), T(abs(c_))) for _, c_ in Ml]
    st.latex(rf"\sum F_y=0\ \Rightarrow\ V'=\theta={sj(vi)}={T(Vc)}\,\frac{{\text{{{uM}}}\cdot\text{{{ul}}}}}{{EI}}")
    st.latex(rf"\sum M_{{cut}}=0\ \Rightarrow\ M'=\Delta={sj(mi)}={T(Mc_)}\,\frac{{\text{{{uM}}}\cdot\text{{{ul}}}^2}}{{EI}}")
    ccw, cw, up, dn = r"\circlearrowleft", r"\circlearrowright", r"\uparrow", r"\downarrow"
    if sym:
        st.latex(rf"\theta={T(Vc)}/EI\ ({ccw if Vc > 0 else cw}),\qquad \Delta={T(Mc_)}/EI\ ({up if Mc_ > 0 else dn})")
    else:
        tv, dv = float(Vc / EIu), float(Mc_ / EIu); d1, d2 = dv * U["fL"] * U["d1f"], dv * U["fL"] * U["d2f"]
        st.latex(rf"\theta=\frac{{V'}}{{EI}}=\frac{{{T(Vc)}}}{{{EIu:.6g}}}={tv:.5g}\,\text{{rad}}={np.degrees(tv):.5g}^\circ\ ({ccw if tv > 0 else cw})")
        st.latex(rf"\Delta=\frac{{M'}}{{EI}}=\frac{{{T(Mc_)}\,\text{{{uM}}}\cdot\text{{{ul}}}^2}}{{{EIu:.6g}\,\text{{{U['EI']}}}}}={dv:.6g}\,\text{{{ul}}}={d1:.5g}\,\text{{{U['d1']}}}"+("" if U['d2'] == ul else rf"={d2:.5g}\,\text{{{U['d2']}}}")+rf"\ ({up if dv > 0 else dn})")
    if xt_ > TOL:
        dd = abs(val(conj["pieces"], "th", xt_, 1.0) - float(Vc)); st.caption(("✅ Matches direct integration" if dd < 1e-7 else "⚠ Differs from direct integration (support jump at this x)") + f" (θ·EI difference {dd:.1e})")
    fg = make_subplots(rows=1, cols=1); fg.add_trace(go.Scatter(x=[0, xt_], y=[0, 0], mode="lines", line=dict(width=5, color="#444"), showlegend=False))
    for q, a_, b_ in segs: shape(fg, q, a_, b_, 1.0)
    for xx, c_ in Fl: arrow(fg, xx, float(c_) > 0, f"R′ = {float(c_):.5g}/EI", None)
    arrow(fg, xt_, Vc < 0, f"V′ = {float(Vc):.5g}/EI", None, color="crimson")
    fg.add_annotation(x=xt_, y=0, text=f"M′ = {float(Mc_):.5g}/EI", yshift=-40, showarrow=False, font=dict(color="crimson"))
    fg.update_layout(height=320, title="Sectioned conjugate beam (loads up to the cut, with V′ and M′)", margin=dict(t=40, b=10)); fg.update_xaxes(title_text=f"x ({ul})")
    st.plotly_chart(fg, use_container_width=True)


# ───────────────────────── UI helpers ─────────────────────────
def badge(n):
    st.markdown(f"<span style='background:#1f77b4;color:#fff;padding:3px 12px;border-radius:12px;font-size:.85rem'>Step {n} of 4</span>",
                unsafe_allow_html=True)


def ni(d, fld, label, f, key, **kw):
    k = f"{key}_{ss.ver}"
    if k not in ss: ss[k] = float(d[fld] / f)
    d[fld] = st.number_input(label, key=k, format="%g", **kw) * f
    return d[fld]


def pos_row(q, cn, cs, hi):
    n, sl = f"pn{q['id']}_{ss.ver}", f"ps{q['id']}_{ss.ver}"
    if n not in ss: ss[n] = ss[sl] = float(round(q["x"] / U["fL"], 6))
    ss[n] = min(ss[n], hi); ss[sl] = min(ss[sl], hi)
    sync = lambda a, b: (lambda: ss.__setitem__(b, ss[a]))
    cn.number_input("x", 0.0, hi, key=n, format="%g", label_visibility="collapsed", on_change=sync(n, sl))
    cs.slider("x", 0.0, hi, key=sl, label_visibility="collapsed", on_change=sync(sl, n))
    q["x"] = ss[n] * U["fL"]


def rm(lst, i): ss.cfg[lst] = [q for q in ss.cfg[lst] if q["id"] != i]
def chg_unit(): ss.unit = ss.unit_w; ss.ver += 1


def add_sup():
    ss.cfg["sup"].append(dict(id=nid(), t=ss.add_s, x=0.0 if ss.add_s == "Fixed" else ss.cfg["L"] / 2))


def add_load():
    L, t = ss.cfg["L"], ss.add_l[0]
    base = {"P": dict(x=L / 2, v=10.0), "U": dict(a=0.0, b=L, w1=5.0, w2=5.0), "T": dict(a=0.0, b=L, w1=0.0, w2=10.0), "M": dict(x=L / 2, v=10.0)}[t]
    ss.cfg["loads"].append(dict(id=nid(), t=t, **base))


def add_zone():
    z = ss.cfg["zones"]; a = max([q["b"] for q in z], default=0.0)
    if a < ss.cfg["L"]: z.append(dict(id=nid(), a=a, b=ss.cfg["L"], k=1.0))


# ───────────────────────── screens ─────────────────────────
TABLE1 = [("Simple end support (pin or roller)", "θ ≠ 0,  Δ = 0", "S ≠ 0,  M = 0", "Simple end support"),
          ("Fixed support", "θ = 0,  Δ = 0", "S = 0,  M = 0", "Free end"),
          ("Free end", "θ ≠ 0,  Δ ≠ 0", "S ≠ 0,  M ≠ 0", "Fixed support"),
          ("Simple interior support (pin or roller)", "θ ≠ 0 and continuous,  Δ = 0", "S ≠ 0 and continuous,  M = 0", "Internal hinge"),
          ("Internal hinge", "θ ≠ 0 and discontinuous,  Δ ≠ 0", "S ≠ 0 and discontinuous,  M ≠ 0", "Simple interior support")]
EXS = [("a", [("Pin", 0), ("Roller", 1)]), ("b", [("Fixed", 0)]), ("c", [("Roller", .22), ("Pin", 1)]),
       ("d", [("Fixed", 0), ("Internal Hinge", .5), ("Pin", 1)]), ("e", [("Pin", 0), ("Internal Hinge", .28), ("Roller", .62), ("Roller", 1)]),
       ("f", [("Fixed", 0), ("Roller", 1)]), ("g", [("Fixed", 0), ("Fixed", 1)]),
       ("h", [("Pin", 0), ("Roller", .25), ("Roller", .5), ("Roller", .75), ("Roller", 1)]),
       ("i", [("Pin", 0), ("Internal Hinge", .5), ("Roller", 1)]), ("j", [("Fixed", 0), ("Internal Hinge", .5)])]


def conj_of(sup):
    """Real supports -> conjugate supports (Table 1), computed from the same rules the solver uses."""
    out = []
    for e in (0.0, 1.0):
        t = next((t for t, x_ in sup if abs(x_ - e) < TOL and t != "Internal Hinge"), None)
        out.append(({"Pin": "Pin", "Roller": "Roller", "Fixed": "Free", "Guided": "Guided", None: "Fixed"}[t], e))
    for t, x_ in sup:
        if TOL < x_ < 1 - TOL: out.append(("Internal Hinge" if t in ("Pin", "Roller") else "Roller", x_))
    return out


def pairs_fig():
    fig = make_subplots(rows=len(EXS), cols=2, horizontal_spacing=0.06, vertical_spacing=0.012, column_titles=("Real beam", "Conjugate beam"))
    for r, (lt, sup) in enumerate(EXS, 1):
        for cl, items in ((1, sup), (2, conj_of(sup))):
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 0], mode="lines", line=dict(width=4, color="#444"), hoverinfo="skip", showlegend=False), row=r, col=cl)
            for t, x_ in items:
                if t == "Free": continue
                h = t == "Internal Hinge"
                fig.add_trace(go.Scatter(x=[x_], y=[0 if t in ("Fixed", "Internal Hinge") else -0.14], mode="markers", hoverinfo="skip", showlegend=False,
                                         marker=dict(symbol=MK[t], size=11 if h else (22 if t == "Fixed" else 16), color="white" if h else "#1f77b4",
                                                     line=dict(width=2, color="#1f77b4"))), row=r, col=cl)
        fig.add_annotation(x=0.5, y=0.75, text=f"<b>({lt})</b>", showarrow=False, xref=f"x{2 * r - 1 if r > 1 else ''} domain", row=r, col=1)
    fig.update_xaxes(visible=False, range=[-0.08, 1.08]); fig.update_yaxes(visible=False, range=[-0.8, 1.0])
    fig.update_layout(height=88 * len(EXS) + 50, margin=dict(t=30, b=5, l=5, r=5)); return fig


if ss.step == 1:
    badge(1)
    st.title("👋 Hello & Welcome to the Conjugate Beam Solver")
    st.subheader("Conjugate Beam Method")
    st.markdown("A **conjugate beam** corresponding to a real beam is a fictitious beam of the same length as the real beam, but it is externally supported "
                "and internally connected such that if the conjugate beam is loaded with the **M/EI diagram** of the real beam, the shear and bending moment "
                "at any point on the conjugate beam are equal, respectively, to the slope and deflection at the corresponding point on the real beam.")
    t1, t2 = st.columns(2)
    t1.info("**Theorem 1:** The slope at a point in the real beam is numerically equal to the shear at the corresponding point in the conjugate beam.")
    t2.info("**Theorem 2:** The displacement of a point in the real beam is numerically equal to the moment at the corresponding point in the conjugate beam.")
    st.latex(r"\theta(x)=V^{*}(x),\qquad \Delta(x)=M^{*}(x)")
    st.subheader("Table 1 — Supports for conjugate beams")
    st.table(pd.DataFrame(TABLE1, columns=["Real beam: type of support", "Real: slope and deflection", "Conjugate: shear and moment", "Conjugate beam: type of support"]).set_index("Real beam: type of support"))
    with st.expander("Real beams and their conjugate beams — examples (a)–(j)", expanded=True):
        st.plotly_chart(pairs_fig(), use_container_width=True)
    st.button("Next → Draw Your Beam", type="primary", on_click=goto, args=(2,))

elif ss.step == 2:
    badge(2); c = ss.cfg
    st.button("← Back to Intro", on_click=goto, args=(1,))
    st.title("✏️ Draw Your Beam")
    ph = st.empty()
    with st.container(border=True):
        st.markdown("**Quick presets**")
        for col, name in zip(st.columns(4), PRESETS): col.button(name, on_click=set_preset, args=(name,), use_container_width=True)
    with st.container(border=True):
        st.subheader("1 · Units & beam length")
        st.selectbox("Unit system", list(UNITS), index=list(UNITS).index(ss.unit), key="unit_w", on_change=chg_unit)
        st.caption("Switching units converts everything you entered. Calculations run in kN, m internally.")
        ni(c, "L", f"Beam length L ({U['L']})", U["fL"], "L", min_value=0.01)
    with st.container(border=True):
        st.subheader("2 · Flexural rigidity (EI)")
        c["sym"] = st.checkbox("Symbolic EI mode — show answers in terms of 1/EI", c["sym"], key=f"sym{ss.ver}")
        if not c["sym"]:
            c["sepEI"] = st.radio("EI input", ["Direct EI value", "Separate E and I"], horizontal=True, index=int(c["sepEI"]), key=f"sep{ss.ver}") == "Separate E and I"
            if c["sepEI"]:
                a1, a2 = st.columns(2)
                with a1: ni(c, "E", f"E — modulus of elasticity ({U['E']})", U["fE"], "E")
                with a2: ni(c, "I", f"I — moment of inertia ({U['I']})", U["fI"], "I")
                st.caption(f"EI = E·I = {c['E'] * c['I'] / U['fEI']:.6g} {U['EI']}")
            else:
                ni(c, "EI", f"EI ({U['EI']})", U["fEI"], "EI")
        c["var"] = st.checkbox("Stepped / varying EI zones", c["var"], key=f"var{ss.ver}")
        if c["var"]:
            st.caption("Each zone has stiffness k × EI (e.g. 2, 1.5, 0.5). Zones must be contiguous from 0 to L.")
            for q in sorted(c["zones"], key=lambda q: q["a"]):
                z = st.columns([1, 1, 1, .5])
                with z[0]: ni(q, "a", f"x₁ ({U['L']})", U["fL"], f"za{q['id']}")
                with z[1]: ni(q, "b", f"x₂ ({U['L']})", U["fL"], f"zb{q['id']}")
                with z[2]: ni(q, "k", "k  (EI × k)", 1, f"zk{q['id']}")
                z[3].button("🗑", key=f"dz{q['id']}", on_click=rm, args=("zones", q["id"]))
            st.button("＋ Add EI zone", on_click=add_zone)
    with st.container(border=True):
        st.subheader("3 · Supports")
        st.caption("Pin r=2 · Roller r=1 · Fixed r=3 · Guided r=2 · Internal Hinge c=1 · Free Overhang r=0. Type a distance or drag the slider.")
        hi = c["L"] / U["fL"]
        for li, q in enumerate(sorted(c["sup"], key=lambda q: q["x"])):
            lb, a, b, s_, d = st.columns([.9, 2, 1.3, 3, .6]); lb.markdown(f"**Support {li + 1}**"); k = f"st{q['id']}_{ss.ver}"
            if k not in ss: ss[k] = q["t"]
            q["t"] = a.selectbox("Type", list(SUP_R), key=k, label_visibility="collapsed",
                                 format_func=lambda t: f"{t} ({'c=1' if t == 'Internal Hinge' else 'r=' + str(SUP_R[t])})")
            pos_row(q, b, s_, hi)
            d.button("🗑", key=f"ds{q['id']}", on_click=rm, args=("sup", q["id"]))
        a, b = st.columns([2, 1])
        a.selectbox("New support type", list(SUP_R), key="add_s", label_visibility="collapsed")
        b.button("＋ Add support", on_click=add_sup)
    with st.container(border=True):
        st.subheader("4 · Loads")
        st.caption("Downward loads are positive. Point moment M₀ is positive clockwise.")
        LN = {"P": "Point load P", "U": "UDL w", "T": "Triangular / trapezoidal", "M": "Point moment M₀"}
        fl_, ff_, fw_, fm_ = U["fL"], U["fF"], U["fw"], U["fM"]
        for q in c["loads"]:
            t = q["t"]; cols = st.columns([2.2, 1, 1, 1, 1, .6]); cols[0].markdown(f"**{LN[t]}**")
            fs = {"P": [("x", "x", fl_, U["L"]), ("v", "P", ff_, U["F"])], "U": [("a", "x₁", fl_, U["L"]), ("b", "x₂", fl_, U["L"]), ("w1", "w", fw_, U["w"])],
                  "T": [("a", "x₁", fl_, U["L"]), ("b", "x₂", fl_, U["L"]), ("w1", "w₁", fw_, U["w"]), ("w2", "w₂", fw_, U["w"])],
                  "M": [("x", "x", fl_, U["L"]), ("v", "M₀", fm_, U["M"])]}[t]
            for col, (fld, nm, f, un) in zip(cols[1:], fs):
                with col: ni(q, fld, f"{nm} ({un})", f, f"{fld}{q['id']}")
            cols[5].button("🗑", key=f"dl{q['id']}", on_click=rm, args=("loads", q["id"]))
        a, b = st.columns([2, 1])
        a.selectbox("New load type", [f"{k} · {v}" for k, v in LN.items()], key="add_l", label_visibility="collapsed")
        b.button("＋ Add load", on_click=add_load)
    try:
        spec = build_spec(); err = None
        ph.plotly_chart(beam_fig(spec), use_container_width=True)
    except Exception as e:
        err = str(e); ph.warning(f"Fix the input to see the drawing: {e}")
    st.button("Check Determinacy →", type="primary", on_click=goto, args=(3,), disabled=err is not None)

elif ss.step == 3:
    badge(3)
    st.button("← Back to Edit Beam", on_click=goto, args=(2,))
    st.title("🔍 Static Determinacy & Stability Check")
    try: P = build_spec()
    except Exception as e: st.error(f"Input problem: {e}"); st.stop()
    with st.container(border=True):
        st.plotly_chart(beam_fig(P), use_container_width=True)
    st.subheader("Reaction unknowns")
    for i, (t, xs) in enumerate(P["sup"], 1):
        st.latex(rf"\text{{Station {stl(P, xs)}: {t} at }}x={xs / U['fL']:.4g}\,\text{{{U['L']}}}\ \Rightarrow\ r_{{{i}}}={SUP_R[t]}")
    rs = [SUP_R[t] for t, _ in P["sup"]]; r = sum(rs); cc = sum(t == "Internal Hinge" for t, _ in P["sup"])
    st.latex(rf"r=\sum r_i={'+'.join(map(str, rs)) or 0}={r}")
    st.latex(rf"c=\text{{number of internal hinges}}={cc},\qquad \text{{equilibrium equations}}=3+c=3+{cc}={3 + cc}")
    st.latex(rf"r={r}\ \ {'=' if r == 3 + cc else ('>' if r > 3 + cc else '<')}\ \ 3+c={3 + cc}")
    st.subheader("Geometric stability checks")
    xs_ = [round(xs, 6) for t, xs in P["sup"] if t in ("Pin", "Roller", "Fixed", "Guided")]
    dup = len(xs_) != len(set(xs_)); nh = sum(t in ("Pin", "Fixed", "Guided") for t, _ in P["sup"])
    solv = True
    if r == 3 + cc and not dup and nh >= 1:
        try: solve_real(P)
        except Unstable: solv = False
    else: solv = r == 3 + cc and not dup and nh >= 1
    chk = [(not dup, "No two supports at the same x"), (nh >= 1, "At least one horizontal restraint (Pin / Fixed / Guided)"),
           (r >= 3 + cc, "Enough restraint (r ≥ 3 + c)"), (solv and r == 3 + cc, "Equilibrium equations give a unique set of reactions (no mechanism)")]
    for ok_, txt in chk: st.markdown(("✅ " if ok_ else "❌ ") + txt)
    if r == 3 + cc and not dup and nh >= 1 and solv:
        st.success("Statically Determinate & Stable ($r = 3 + c$)")
        st.button("Next → Proceed to Conjugate Beam Calculation", type="primary", on_click=goto, args=(4,))
    else:
        st.error(BAN)
        st.caption("Indeterminate (r > 3 + c)." if r > 3 + cc else "Unstable (r < 3 + c, duplicate supports, or a mechanism).")
        st.button("← Modify Beam Supports", type="primary", on_click=goto, args=(2,))

else:
    badge(4); c = ss.cfg
    b1, b2, _ = st.columns([1.3, 1, 5])
    b1.button("← Back to Determinacy Check", on_click=goto, args=(3,)); b2.button("Start New Beam", on_click=lambda: (set_preset("Simply Supported Beam"), goto(1)))
    st.title("📐 Conjugate Beam Calculation")
    try:
        P = build_spec(); real = solve_real(P); conj = solve_conj(P, real)
    except Exception as e:
        st.error(BAN if isinstance(e, Unstable) else f"Input problem: {e}"); st.stop()
    sym = c["sym"]; EIsi = ei_si(); EIv = 1.0 if sym else EIsi
    meth = st.radio("Solution method", ["A · Moment diagram by parts (area–moment, default)", "B · Composite piecewise integration"], horizontal=True)
    parts = xr = None
    if meth.startswith("A"):
        sl = list(enumerate(P["bp"]))
        ch = st.selectbox("Reference station for the parts diagram (x_ref)", sl, format_func=lambda q: f"Station {chr(65 + q[0])} (x = {q[1] / U['fL']:.2f} {U['L']}" + "".join(f", {t}" for t, x_ in P["sup"] if abs(x_ - q[1]) < TOL) + ")")
        xr = ch[1]; parts = make_parts(P, real, xr); connB = conj; conj = solve_conj(P, real, parts)
        err_ = max(abs(val(conj["pieces"], k_, v_, 1.0) - val(connB["pieces"], k_, v_, 1.0)) for k_ in ("th", "de") for v_ in np.linspace(0, P["L"], 25))
        st.caption(("✅ Matches the piecewise-integration result" if err_ < 1e-8 else "⚠ Differs from piecewise integration") + f" (max difference {err_:.1e})")
    Pu = to_user(P); realu = solve_real(Pu); EIu = 1.0 if sym else EIsi / U["fEI"]; xru = round(xr / U["fL"], 9) if parts else None
    partsu = make_parts(Pu, realu, xru) if parts else None; conju = solve_conj(Pu, realu, partsu)
    st.subheader("Interactive diagrams & position probe")
    xu = st.slider(f"Probe position x ({U['L']})", 0.0, P["L"] / U["fL"], P["L"] / U["fL"] / 2, P["L"] / U["fL"] / 200)
    xs = xu * U["fL"]; th, de = val(conj["pieces"], "th", xs, EIv), val(conj["pieces"], "de", xs, EIv)
    m1, m2, m3 = st.columns(3)
    if sym:
        m1.metric("θ  (rad)", f"{th:.5g} / EI"); m2.metric("Δ  (m)", f"{de:.5g} / EI")
        m3.caption("Symbolic mode: coefficients are in kN, m units, e.g. −125.0 / EI.")
    else:
        m1.metric("θ", f"{th:.5g} rad", f"{np.degrees(th):.5g}°", delta_color="off")
        m2.metric("Δ", f"{de * U['d1f']:.5g} {U['d1']}", f"{de * U['d2f']:.5g} {U['d2']}", delta_color="off")
        X, Y = curve(conj["pieces"], "de", EIv); i = int(np.argmax(np.abs(Y)))
        m3.metric("Max |Δ|", f"{abs(Y[i]) * U['d1f']:.5g} {U['d1']}", f"at x ≈ {X[i] / U['fL']:.4g} {U['L']}", delta_color="off")
    st.plotly_chart(aligned2(P, real, conj, EIv, sym, xs, parts), use_container_width=True)

    st.subheader("Step 0 — Units and flexural rigidity")
    st.markdown(f"Every step below is worked in **{U['F']}** and **{U['L']}**.")
    if sym: st.latex(r"EI\ \text{is kept symbolic; zone multipliers k scale it.}")
    elif c["sepEI"]:
        st.latex(rf"E={c['E'] / U['fE']:g}\,\text{{{U['E']}}},\qquad I={c['I'] / U['fI']:g}\,\text{{{U['I']}}}")
        st.latex(rf"EI=E\cdot I={EIu:.6g}\,\text{{{U['EI']}}}\quad(\text{{unit conversion applied}})")
    else: st.latex(rf"EI={EIu:.6g}\,\text{{{U['EI']}}}")
    solution(Pu, realu, conju, partsu, xru)
    if parts:
        st.subheader("Step 4 — Conjugate beam split at its hinges (span-by-span FBDs)"); span_fbd(Pu, conju, partsu, 1.0, True)
        st.subheader("Step 5 — Target point: similar triangles, then area × centroid distance"); section_tb(Pu, conju, partsu, EIu, sym)
    if not sym:
        st.markdown("**Numerical results (EI substituted):**")
        for bp in P["bp"]:
            st.latex(rf"x={bp / U['fL']:.4g}\,\text{{{U['L']}}}:\ \theta={val(conj['pieces'], 'th', bp, EIv):.5g}\,\text{{rad}},\ \ \Delta={val(conj['pieces'], 'de', bp, EIv) * U['d1f']:.5g}\,\text{{{U['d1']}}}")

    txt, html = report(Pu, realu, conju, "EI symbolic" if sym else f"EI = {EIu:.6g} {U['EI']}", partsu)
    d1, d2, _ = st.columns([1.4, 1.4, 4])
    d1.download_button("⬇ Download Solution Summary (.txt)", txt, "conjugate_beam_solution.txt")
    d2.download_button("⬇ Download Solution Summary (.html)", html, "conjugate_beam_solution.html", mime="text/html")

    st.divider()
    with st.container(border=True):
        st.subheader("Would you like us to show the Shear and Moment Diagram of this beam?")
        y, n, _ = st.columns([1.5, 1, 5])
        y.button("Yes, Show V & M Diagrams", type="primary", on_click=lambda: ss.update(show_sm=True))
        n.button("No, Thanks", on_click=lambda: ss.update(show_sm=False))
    if ss.show_sm is False: st.info("No problem — use “Start New Beam” or go back to edit this one.")
    if ss.show_sm:
        st.plotly_chart(sm_fig2(P, real), use_container_width=True)
        st.markdown("**Shear force equations** (V = dM/dx, kN)"); pieces_latex(real["pieces"], "V", "V")
        st.markdown("**Bending moment equations** (kN·m)"); pieces_latex(real["pieces"], "M", "M")
