"""Turns one or more test results into a self-contained animated HTML page."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from soilmodels.labtests import TESTS
from soilmodels.tensor import principal

HERE = Path(__file__).parent
MAX_POINTS, MAX_FRAMES = 1800, 260

# label, whether the quantity is drawn on a log axis
QUANT = {
    "p": "Mean effective stress p′ (kPa)", "q": "Deviatoric stress q (kPa)", "eta": "Stress ratio η = q/p′", "e": "Void ratio e", "ev": "Volumetric strain εᵥ (%)",
    "eq": "Deviatoric strain ε_q (%)", "ea": "Axial strain εₐ (%)", "gamma": "Shear strain γ (%)", "tau": "Shear stress τ (kPa)", "sv": "Vertical effective stress σ′ᵥ (kPa)",
    "u": "Excess pore pressure Δu (kPa)", "ru": "Pore pressure ratio rᵤ", "cyc": "Number of cycles N", "psi": "State parameter ψ", "theta": "Lode angle θ (°)",
}


def _sig(x, n=5):
    """Short JSON numbers."""
    a = np.asarray(x, float)
    if a.ndim == 0:
        return float(f"{float(a):.{n}g}") if np.isfinite(a) else 0.0
    return [_sig(v, n) for v in a]


def _measure(columns):
    d = sum(np.abs(np.diff(c, prepend=c[0])) / (np.ptp(c) + 1e-9) for c in columns)
    d = d + 0.3 * d.sum() / len(d)
    return np.cumsum(d) / d.sum()


def _pick(m, n):
    if len(m) <= n:
        return np.arange(len(m))
    return np.unique(np.r_[0, np.searchsorted(m, np.linspace(0, 1, n)).clip(0, len(m) - 1), len(m) - 1])


def _center(sig, a, s1, s2):
    """Back-stress ratio in the stress eigenframe, along s, and in the shear plane."""
    dx, dy = 0.5 * (sig[1] - sig[0]), sig[3] / np.sqrt(2)
    d = 0.5 * (s1 - s2)
    ax, ay, am = 0.5 * (a[1] - a[0]), a[3] / np.sqrt(2), 0.5 * (a[0] + a[1])
    ad = (ax * dx + ay * dy) / d if abs(d) > 1e-6 else ax
    p = sig[:3].sum() / 3
    s = sig - p * np.array([1, 1, 1, 0])
    n = np.sqrt(s @ s)
    cq = np.sqrt(1.5) * (a @ s / n if n > 1e-9 else a[1])
    return [am + ad, am - ad, a[2]], cq * (1 if s1 >= s2 else -1), [np.sqrt(0.75) * (a[1] - a[0]), np.sqrt(1.5) * a[3]]


def events(r):
    """Milestones worth pausing at: (index, short label, explanation)."""
    o, t, ev = r.out, TESTS[r.setup.test], []
    und, comp = bool(t.get("undrained")), t["kind"] == "comp"
    x = np.abs(o["gamma"] if t["kind"] == "dss" else o["ea"])
    cyclic = r.setup.mode.startswith("cyc")
    n = len(x)
    if r.plastic.any() and not r.model.cone and not r.model.hypo:
        i = int(np.argmax(r.plastic))
        if i > 3:
            ev.append((i, "First yield", "The stress point reaches the yield surface; plastic strain begins."))
    if not comp and not cyclic:
        q = np.abs(o["tau"]) if t["kind"] == "dss" else o["qabs"]
        i = int(np.argmax(q))
        if q[-1] < 0.97 * q[i] and i > 3:
            ev.append((i, "Peak strength", "Shear stress is at its maximum and softening follows."))
        y = o["p"] if und else -o["ev"]
        j = int(np.argmin(y))
        if 3 < j < n - 3 and y[-1] - y[j] > (0.02 * o["p"][0] if und else 0.02) and r.setup.mode != "loop":
            ev.append((j, "Phase transformation", "Behaviour changes from contractive to dilative here."))
    if cyclic and und:
        ru = 1 - o["p"] / o["p"][0]
        if ru.max() >= 0.95:
            i = int(np.argmax(ru >= 0.95))
            ev.append((i, "Initial liquefaction", f"p′ has fallen by 95% after {o['cyc'][i]:.1f} cycles."))
    if cyclic and x.max() >= 3:
        i = int(np.argmax(x >= 3))
        ev.append((i, "3% strain", f"Shear or axial strain reaches 3% after {o['cyc'][i]:.1f} cycles."))
    if r.after is not None and r.after.any():
        i = int(np.argmax(r.after >= 1))
        ev.append((i, "Reconsolidation", f"The shear strain is back at zero and water drains. The volume falls by {o['ev'][-1]:.2f}%."))
    if not comp and not cyclic and "psi" in o and abs(o["psi"][-1]) < 0.006 and abs(o["psi"][0]) > 0.012:
        i = int(np.argmax(np.abs(o["psi"]) < 0.006))
        ev.append((i, "Near critical state", "The state parameter is almost zero."))
    return sorted(ev)


def payload(r, label):
    o, m, t = r.out, r.model, TESTS[r.setup.test]
    dss, comp = t["kind"] == "dss", t["kind"] == "comp"
    sx, sy = (o["gamma"], o["tau"]) if dss else ((o["ea"], o["sv"]) if comp else (o["ea"], o["q"]))
    ev = events(r)
    ms = _measure([sx, sy, o["p"]])
    keep = _pick(ms, MAX_POINTS)
    fr = _pick(ms, MAX_FRAMES)
    must = [e[0] for e in ev]
    keep = np.unique(np.r_[keep, fr, must]).astype(int)
    fr = np.unique(np.r_[fr, must]).astype(int)
    pmax = 1.15 * max(o["p"].max(), 1.0)
    table, index, frames = [], {}, []
    for i in fr:
        st = r.states[i]
        out = []
        for s in m.surfaces(st, pmax):
            d = {"id": s["id"], "name": s["name"], "P": _sig(s["P"]), "Q": _sig(s["Q"]), "g": _sig(s["g"], 4)}
            if s["center"] is not None:
                a, b, c = _center(st.sig, s["center"], o["s1"][i], o["s2"][i])
                d.update(c3=_sig(a), cq=_sig(b), cr=_sig(c))
            js = json.dumps(d, separators=(",", ":"))
            if js not in index:
                index[js] = len(table)
                table.append(js)
            out.append(index[js])
        frames.append(out)
    data = {k: _sig(o[k][keep]) for k in QUANT if k in o}
    data["s1"], data["s2"], data["s3"] = (_sig(o[k][keep]) for k in ("s1", "s2", "s3"))
    p = np.maximum(r.sig[:, :3].sum(1) / 3, 1e-6)
    data["rx"] = _sig((np.sqrt(0.75) * (r.sig[:, 1] - r.sig[:, 0]) / p)[keep])
    data["ry"] = _sig((np.sqrt(1.5) * r.sig[:, 3] / p)[keep])
    # secant stiffness from the start of the test (meaningful for monotonic loading)
    if not comp and not r.setup.mode.startswith("cyc"):
        num, den = (o["tau"] - o["tau"][0], o["gamma"] / 100) if dss else (o["q"] - o["q"][0], 3 * np.maximum(o["eq"], 1e-9) / 100 * np.sign(o["ea"] + 1e-15))
        with np.errstate(divide="ignore", invalid="ignore"):
            G = np.where(np.abs(den) > 1e-9, num / den, np.nan) / 1000
        G[0] = G[1]
        data["G"], data["g_abs"] = _sig(G[keep]), _sig(np.maximum(np.abs(o["gamma"]) if dss else np.sqrt(3) * o["eq"], 1e-5)[keep])
    if r.setup.mode.startswith("cyc"):
        prog = o["cyc"] + r.after * max(1.0, 0.15 * o["cyc"][-1])
    else:
        z = o["sv"] if comp else sx
        prog = np.cumsum(np.abs(np.diff(z, prepend=z[0])))
    pgrid = np.geomspace(max(min(o["p"].min(), 20.0), 0.5), 1.3 * max(o["p"].max(), 100.0), 50)
    csl, ncl = m.csl(pgrid), m.ncl(pgrid)
    names = list(o["internals"])
    act = [", ".join(dict.fromkeys(m.mech_names[j] for j in r.active[i])) if r.active[i] and m.mech_names else "" for i in fr]
    pos = {k: j for j, k in enumerate(keep)}
    return {
        "label": label, "model": m.name, "data": data, "frames": [pos[i] for i in fr], "surf": frames, "act": act, "pl": [int(r.plastic[i]) for i in fr],
        "table": "[" + ",".join(table) + "]", "prog": _sig(prog[fr], 6), "internals": names, "iv": [_sig(o["internals"][k][keep]) for k in names],
        "events": [{"f": int(np.searchsorted(fr, i)), "name": a, "text": b} for i, a, b in ev],
        "pgrid": _sig(pgrid), "csl": None if csl is None else _sig(csl), "ncl": None if ncl is None else _sig(ncl), "pmax": pmax, "message": r.message,
    }


def _views(kind, undrained, cyclic, runs, recon=False):
    has = lambda k: any(k in r["data"] for r in runs)  # noqa: E731
    main = {"dss": ("gamma", "tau"), "comp": ("ea", "sv")}.get(kind, ("ea", "q"))
    v = [dict(id="s3d", title="Principal stress space (3D)", kind="3d"), dict(id="pq", title="Stress path: p′–q", kind="xy", x="p", y="q", surf="pq"),
         dict(id="ss", title="Stress–strain", kind="xy", x=main[0], y=main[1]), dict(id="pi", title="Deviatoric (π) plane", kind="pi"),
         dict(id="ratio", title="Stress-ratio plane", kind="ratio")]
    x = "gamma" if kind == "dss" else "ea"
    v += [dict(id="ev", title="Volume change", kind="xy", x=x, y="ev"), dict(id="ep", title="Compression plane: e–ln p′", kind="xy", x="p", y="e", logx=True, surf="ep")]
    if kind == "dss":
        v.append(dict(id="svt", title="Simple shear path: σ′ᵥ–τ", kind="xy", x="sv", y="tau"))
    if undrained:
        v.append(dict(id="u", title="Excess pore pressure", kind="xy", x=x, y="u"))
    v.append(dict(id="eta", title="Stress ratio vs strain", kind="xy", x=x, y="eta"))
    if has("psi"):
        v.append(dict(id="psi", title="State parameter vs strain", kind="xy", x=x, y="psi"))
    if has("G"):
        v.append(dict(id="G", title="Secant shear modulus decay", kind="xy", x="g_abs", y="G", logx=True))
    if cyclic:
        v += [dict(id="nru", title="Pore pressure ratio vs cycles", kind="xy", x="cyc", y="ru"), dict(id="nx", title="Strain vs cycles", kind="xy", x="cyc", y=x)]
        if not undrained:
            v = [w for w in v if w["id"] != "nru"] + [dict(id="nev", title="Volumetric strain vs cycles", kind="xy", x="cyc", y="ev")]
    v.append(dict(id="lode", title="Lode angle vs strain", kind="xy", x=x, y="theta"))
    names = list(dict.fromkeys(n for r in runs for n in r["internals"]))
    v += [dict(id=f"i{j}", title=f"{n}", kind="xy", x="cyc" if cyclic else x, y=n, internal=True) for j, n in enumerate(names)]
    if cyclic:
        d = ["s3d", "ratio" if kind == "dss" else "pq", "ss", "svt" if kind == "dss" else "pi", "nru" if undrained else "nev", "nx"]
        if recon:
            v.append(dict(id="rec", title="Settlement: σ′ᵥ–εᵥ", kind="xy", x="sv", y="ev"))
            d[1] = "rec"
    elif kind == "comp":
        d = ["s3d", "pq", "ep", "ss", "pi", "i0" if names else "eta"]
    else:
        d = ["s3d", "pq", "ss", "pi", "u" if undrained else "ev", "ep" if has("psi") or any(r["csl"] for r in runs) else "eta"]
    return v, d


def build(results, labels, title, dark=False):
    """Self-contained HTML; results share the same test."""
    runs = [payload(r, lab) for r, lab in zip(results, labels)]
    s = results[0].setup
    t = TESTS[s.test]
    views, default = _views(t["kind"], bool(t.get("undrained")), s.mode.startswith("cyc"), runs, s.mode == "cyc_recon")
    tables = [r.pop("table") for r in runs]
    doc = json.dumps(dict(title=title, runs=runs, views=views, default=default, labels={**QUANT, "G": "Secant shear modulus G (MPa)", "g_abs": "Shear strain γ (%)"},
                          progress="cycles" if s.mode.startswith("cyc") else ("σ′ᵥ" if t["kind"] == "comp" else "strain")), separators=(",", ":"), ensure_ascii=False)
    doc = doc[:-1] + ',"tables":[' + ",".join(tables) + "]}"
    html = (HERE / "player.html").read_text(encoding="utf-8")
    return html.replace("/*DATA*/null", doc.replace("</", "<\\/")).replace("%TITLE%", title.replace("&", "&amp;").replace("<", "&lt;")).replace("%THEME%", "dark" if dark else "light")


__all__ = ["build", "events", "principal"]
