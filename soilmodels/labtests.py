"""Single-element laboratory tests under mixed stress/strain control."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import step
from .tensor import SQ2, invariants, principal_path

X, Y, Z, T = range(4)


def _u(*idx):
    v = np.zeros(4)
    for i, c in idx:
        v[i] = c
    return v


ZERO = np.zeros(4)
Q_AX = _u((Y, 1), (X, -1))
TAU = _u((T, 1 / SQ2))
VOLV = _u((X, 1), (Y, 1), (Z, 1))

# Each row is (stress coefficients, strain coefficients). The last row is driven.
TESTS = {
    "txcd": dict(name="Triaxial, drained", kind="tx", rows=[(_u((X, 1)), ZERO), (_u((Z, 1)), ZERO), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))], meas=Q_AX),
    "txcu": dict(name="Triaxial, undrained", kind="tx", rows=[(ZERO, VOLV), (_u((X, 1), (Z, -1)), ZERO), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))], meas=Q_AX, undrained=True),
    "psd": dict(name="Plane strain (biaxial), drained", kind="tx", rows=[(_u((X, 1)), ZERO), (ZERO, _u((Z, 1))), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))], meas=Q_AX, ps=True),
    "psu": dict(name="Plane strain (biaxial), undrained", kind="tx", rows=[(ZERO, VOLV), (ZERO, _u((Z, 1))), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))], meas=Q_AX, undrained=True, ps=True),
    "dssd": dict(name="Direct simple shear, drained", kind="dss", rows=[(ZERO, _u((X, 1))), (_u((Y, 1)), ZERO), (ZERO, _u((Z, 1))), (ZERO, _u((T, SQ2)))], meas=TAU, ps=True),
    "dssu": dict(name="Direct simple shear, undrained", kind="dss", rows=[(ZERO, _u((X, 1))), (ZERO, _u((Y, 1))), (ZERO, _u((Z, 1))), (ZERO, _u((T, SQ2)))], meas=TAU, undrained=True, ps=True),
    "tt": dict(name="True triaxial, constant p′ and b", kind="tt", rows=None, meas=Q_AX),
    # driven by the volume change: at low K0 an axial strain could also be met by shear failure
    "iso": dict(name="Isotropic compression", kind="comp", rows=[(_u((X, 1), (Y, -1)), ZERO), (_u((Z, 1), (Y, -1)), ZERO), (ZERO, _u((T, 1))), (ZERO, VOLV)], meas=VOLV / 3),
    "oed": dict(name="One-dimensional (oedometer) compression", kind="comp", rows=[(ZERO, _u((X, 1))), (ZERO, _u((Z, 1))), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))], meas=_u((Y, 1)), ps=True),
}


@dataclass
class Setup:
    test: str = "txcd"
    sv0: float = 100.0       # initial vertical effective stress, kPa
    K0: float = 1.0
    mode: str = "mono"       # mono | extension | loop | cyc_stress | cyc_strain | cyc_recon (simple shear)
    strain: float = 10.0     # % target (axial, or shear for DSS)
    smax: float = 800.0      # kPa target for compression tests
    amp: float = 20.0        # kPa (q or tau) or % strain amplitude
    bias: float = 0.0        # kPa mean stress of a stress-controlled cycle
    cycles: int = 10
    b: float = 0.5           # true triaxial intermediate stress ratio
    strain_limit: float = 10.0  # % at which a cyclic test stops
    fine: float = 1.0        # divides the step size


@dataclass
class Result:
    model: object
    setup: Setup
    sig: np.ndarray
    eps: np.ndarray
    e: np.ndarray
    cyc: np.ndarray
    plastic: np.ndarray
    active: list
    states: list
    message: str = ""
    after: np.ndarray = None  # progress of the stages that follow the cycles
    out: dict = field(default_factory=dict)


def _segments(s, kind):
    """(direction, 'strain'|'stress', target) list describing the loading.
    'weaken', 'home' and 'recon' mark a loss of strength, the return to zero
    shear strain and one-dimensional reconsolidation."""
    if kind == "comp":
        if s.mode == "loop":
            return [(1, "stress", s.sv0 + 0.4 * (s.smax - s.sv0)), (-1, "stress", 0.7 * s.sv0 if s.smax < 2 * s.sv0 else s.sv0), (1, "stress", s.smax)]
        return [(1, "stress", s.smax)]
    if s.mode == "extension":
        return [(-1, "strain", -s.strain / 100)]
    if s.mode == "loop":
        return [(1, "strain", 0.3 * s.strain / 100), (-1, "ratio", 0.05), (1, "strain", s.strain / 100)]
    if s.mode in ("cyc_stress", "cyc_recon"):
        seg = [(1, "stress", s.bias + s.amp)]
        for i in range(s.cycles):
            seg += [(-1, "stress", s.bias - s.amp), (1, "stress", s.bias + s.amp)]
        return seg + ([(0, "home", 0.0), (1, "recon", s.sv0)] if s.mode == "cyc_recon" else [])
    if s.mode == "cyc_strain":
        a = s.amp / 100
        seg = [(1, "strain", a)]
        for i in range(s.cycles):
            seg += [(-1, "strain", -a), (1, "strain", a)]
        return seg
    return [(1, "strain", s.strain / 100)]


def run(model, s: Setup, max_steps=60000):
    t = TESTS[s.test]
    kind = t["kind"]
    if model.plane_strain_only and not t.get("ps"):
        raise ValueError(f"{model.name} is formulated for plane strain; choose a DSS or plane-strain test.")
    sh = s.K0 * s.sv0
    sig0 = np.array([sh, s.sv0, sh, 0.0])
    rows = t["rows"]
    if kind == "tt":
        rows = [(VOLV, ZERO), (_u((Z, 1), (X, -(1 - s.b)), (Y, -s.b)), ZERO), (ZERO, _u((T, 1))), (ZERO, _u((Y, 1)))]
    S = np.array([r[0] for r in rows])
    E = np.array([r[1] for r in rows])
    recon = s.mode == "cyc_recon"
    if recon and s.test != "dssu":
        raise ValueError("reconsolidation follows undrained simple shear only")
    st = model.start(sig0)
    meas, drv = t["meas"], E[3]
    Y0 = S @ st.sig + E @ st.eps
    cyclic = s.mode.startswith("cyc")
    seg = _segments(s, kind)
    if s.mode == "mono" and model.p.get("Fsu", 1.0) < 1:
        seg = [(1, "strain", s.strain / 200), (0, "weaken", 0.0), (1, "strain", s.strain / 100)]
    if cyclic:
        base = 1e-4 if s.mode in ("cyc_stress", "cyc_recon") else min(2e-4, s.amp / 100 / 60)
    elif kind == "comp":
        base = 2e-4
    else:
        base = s.strain / 100 / 700
    base /= s.fine
    saved_deta = model.deta
    model.deta = saved_deta / s.fine
    hist = [(st.copy(), 0.0, False, [], 0.0)]
    msg, driven, n = "", 0.0, 0
    peak, skip, stage, cyc = 0.0, False, 0, 0.0
    try:
        for iseg, (sgn, typ, target) in enumerate(seg):
            if typ == "weaken":
                model.weaken(st)
                continue
            if typ == "home":
                model.after_shaking(st)
                sgn, typ, stage = -np.sign(driven) or 1.0, "strain", 1
            elif typ == "recon":  # drained, no lateral or shear strain
                S, E = np.zeros((4, 4)), np.array([_u((X, 1)), _u((T, 1)), _u((Z, 1)), _u((Y, 1))])
                meas, drv, typ, stage = _u((Y, 1)), E[3], "stress", 2
                Y0, driven, base = E @ st.eps, drv @ st.eps, base / 4
            elif skip:
                continue
            begin = meas @ st.sig if typ != "strain" else drv @ st.eps
            follow = False
            if typ == "ratio":
                target, typ, follow = target * begin, "stress", True
            span = abs(target - begin) + 1e-12
            while True:
                if typ == "strain":
                    left = sgn * (target - driven)
                    if left <= 1e-12:
                        break
                    inc, room = min(base, left), None
                else:
                    room = sgn * (target - meas @ st.sig)
                    if room <= 1e-4 * max(abs(target), 1.0):
                        break
                    inc = base
                Yt = Y0.copy()
                Yt[3] = driven
                resid = Yt - S @ st.sig - E @ st.eps
                drive = np.array([0, 0, 0, sgn * inc])
                frac, how, act = step(model, st, S, E, resid, drive, room, sgn * meas, follow)
                driven += sgn * inc * frac
                n += 1
                if not np.isfinite(st.sig).all():
                    st = hist[-1][0]
                    msg = "Stopped: the stress state became undefined."
                    break
                now = meas @ st.sig if typ == "stress" else driven
                prog = min(1.0, abs(now - begin) / span)
                if not stage:
                    cyc = (0.25 * prog if iseg == 0 else 0.25 + 0.5 * (iseg - 1) + 0.5 * prog) if cyclic else 0.0
                hist.append((st.copy(), cyc, how == "plastic", act, stage - 1 + prog if stage else 0.0))
                lim = s.strain_limit if cyclic else 40.0
                if abs(driven) * 100 >= lim and stage != 1:
                    if recon and not stage:
                        skip = True
                        break
                    msg = f"Stopped at the {lim:g}% strain limit."
                    break
                if n >= max_steps:
                    msg = "Stopped at the step limit."
                    break
                if typ == "stress" and not cyclic:
                    peak = max(peak, abs(now))
            if msg:
                break
    finally:
        model.deta = saved_deta
    sts = [h[0] for h in hist]
    res = Result(model, s, np.array([q.sig for q in sts]), np.array([q.eps for q in sts]), np.array([q.e for q in sts]),
                 np.array([h[1] for h in hist]), np.array([h[2] for h in hist]), [h[3] for h in hist], sts, msg, np.array([h[4] for h in hist]))
    res.out = derive(res, t)
    return res


def derive(r, t):
    """Everything the plots need, in engineering units (kPa, %)."""
    sig, eps, s = r.sig, r.eps, r.setup
    p, q, c3 = invariants(sig.T)
    pr = principal_path(sig)
    sign = np.where(pr[:, 0] >= pr[:, 1], 1.0, -1.0)
    qs = sign * q
    ev = eps[:, :3].sum(1)
    de = eps[:, :3] - ev[:, None] / 3
    eq = np.sqrt(2 / 3 * ((de**2).sum(1) + eps[:, 3] ** 2))
    dss = t["kind"] == "dss"
    ref0 = sig[0, Y] if dss else sig[0, X]
    u = ref0 - (sig[:, Y] if dss else sig[:, X]) if t.get("undrained") else np.zeros(len(p))
    o = dict(p=p, q=qs, qabs=q, eta=qs / np.maximum(p, 1e-6), theta=np.degrees(np.arccos(c3) / 3), e=r.e, ev=ev * 100, eq=eq * 100,
             ea=eps[:, Y] * 100, gamma=eps[:, T] * SQ2 * 100, tau=sig[:, T] / SQ2, sv=sig[:, Y], sh=sig[:, X], sz=sig[:, Z],
             s1=pr[:, 0], s2=pr[:, 1], s3=pr[:, 2], u=u, ru=u / ref0, cyc=r.cyc)
    o["qx"] = sig[:, Y] - sig[:, X]
    csl = r.model.csl(np.maximum(p, 0.05))
    if csl is not None:
        o["psi"] = r.e - csl + np.array([x.k.get("shift", 0.0) for x in r.states])
    keys = r.model.internals(r.states[0]).keys()
    vals = [r.model.internals(x) for x in r.states]
    o["internals"] = {k: np.array([v[k] for v in vals], float) for k in keys}
    return o
