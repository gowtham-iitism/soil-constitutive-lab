"""Model base class and the mixed-control elastoplastic integrator.

Every model is written in the classical rate form

    d(sigma) = De : (d(eps) - sum_i lambda_i r_i)
    lambda_i from consistency:  n_i : d(sigma) - H_i lambda_i = 0

and supplies: the yield functions f_i, their gradients n_i, the flow
directions r_i, the plastic moduli H_i and the hardening rules. One explicit
integrator with yield-crossing detection, sub-stepping and drift correction
then serves all of them, so differences between plots are differences between
MODELS and not between numerical schemes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tensor import I2, elastic_matrix, invariants, norm, num_gradient, tr

THETA = np.linspace(0.0, 2 * np.pi, 61)
C3 = np.cos(3 * THETA)


@dataclass
class P:
    """One user-editable model parameter."""

    key: str
    label: str
    default: object
    lo: float = 0.0
    hi: float = 1e9
    step: float = 0.01
    help: str = ""
    choices: tuple = ()
    group: str = "Main"


@dataclass
class State:
    sig: np.ndarray
    eps: np.ndarray
    e: float
    e0: float
    k: dict = field(default_factory=dict)  # values are replaced, never mutated

    def copy(self):
        return State(self.sig, self.eps, self.e, self.e0, dict(self.k))


class Model:
    key = ""
    name = ""
    family = ""
    blurb = ""
    equations: list = []
    notes: list = []
    refs: list = []
    params: list = []
    plane_strain_only = False
    mech_names: tuple = ()
    tol_rel = 1e-4
    advice = ""  # warning about the chosen parameters, shown by the app
    paraelastic = False  # True: stiffness depends on the strain direction, see look_ahead
    cone = False  # True: thin kinematic cone, integrated by step_cone
    hypo = False  # True: no yield surface, integrated by the model's own hypo_step
    deta = 0.02  # largest stress change per step, as a fraction of p

    def __init__(self, **kw):
        self.p = {q.key: q.default for q in self.params}
        unknown = set(kw) - set(self.p)
        if unknown:
            raise KeyError(f"unknown parameters for {self.key}: {sorted(unknown)}")
        self.p.update(kw)
        self.setup()

    # --- to be supplied by the models ---------------------------------------
    def setup(self):
        pass

    def init(self, sig0):
        """Return (void ratio, internal variables) for the initial stress."""
        return 0.7, {}

    def moduli(self, st):
        raise NotImplementedError

    def De(self, st):
        return elastic_matrix(*self.moduli(st))

    def yields(self, sig, st):
        raise NotImplementedError

    def mech(self, i, st):
        """(n, r, H, apply) of mechanism i; apply(lam) updates st.k."""
        raise NotImplementedError

    def select(self, active, st):
        return active

    def post(self, st, deps):
        pass

    def after_shaking(self, st):
        """Called when a cyclic test ends and reconsolidation begins."""

    def look_ahead(self, st, deps):
        """Prepare a stiffness that depends on the coming strain increment.
        Return True if it changed enough to predict the increment again."""

    def surfaces(self, st, pmax):
        return []

    def internals(self, st):
        return {}

    def csl(self, p):
        return None

    def ncl(self, p):
        return None

    # --- shared helpers -------------------------------------------------------
    def start(self, sig0):
        e, k = self.init(np.asarray(sig0, float))
        return State(np.asarray(sig0, float), np.zeros(4), e, e, k)

    def correct(self, st, active):
        """Return the stress to the yield surface at constant total strain."""
        for _ in range(8):
            tol = 0.1 * self.tol_rel * (abs(tr(st.sig)) / 3 + 1.0)
            f = self.yields(st.sig, st)
            bad = [i for i in self.select(list(range(len(f))), st) if f[i] > tol]
            if not bad:
                return
            i = max(bad, key=lambda j: f[j])
            n, r, H, apply = self.mech(i, st)
            dr = self.De(st) @ r
            den = n @ dr + H
            if den <= 0:
                den = n @ dr
            dl = f[i] / den
            st.sig = st.sig - dr * dl
            apply(dl)


def surface(sid, name, P_, Q, g=None, center=None):
    """Surface as q(p, theta) = Q(p) g(theta) around p*center."""
    return dict(id=sid, name=name, P=np.asarray(P_, float), Q=np.asarray(Q, float),
                g=np.ones_like(THETA) if g is None else np.asarray(g, float), center=center)


def step(model, st, S, E, resid, drive, room=None, meas=None, follow=False):
    """Advance one increment under the mixed control S.dsig + E.deps = dY.

    drive is the wanted increment of the control vector and resid the unbalance
    left by the previous step. meas . sig is the controlled stress and room the
    distance left to its reversal target. Returns (fraction of drive applied,
    'elastic' | 'plastic', list of active mechanisms).
    """
    if model.hypo:
        return model.hypo_step(st, S, E, resid, drive, room, meas)
    if model.cone:
        return step_cone(model, st, S, E, resid, drive, room, meas, follow)
    if model.paraelastic:
        for _ in range(2):  # predict the increment, then set the stiffness for it
            trial = st.copy()
            step_plain(model, trial, S, E, resid, drive, room, meas)
            if not model.look_ahead(st, trial.eps - st.eps):
                break
    return step_plain(model, st, S, E, resid, drive, room, meas)


def step_plain(model, st, S, E, resid, drive, room, meas):
    """Explicit step with yield-crossing detection and drift correction."""
    De = model.De(st)
    pm = tr(st.sig) / 3
    tol = model.tol_rel * (abs(pm) + 1.0)
    f = model.yields(st.sig, st)
    active = model.select([i for i in range(len(f)) if f[i] > -tol], st)
    mechs = {i: model.mech(i, st) for i in active}
    rhs = np.column_stack([resid, drive])
    while True:
        if active:
            N = np.array([mechs[i][0] for i in active])
            R = np.array([mechs[i][1] for i in active]).T
            NDe, DeR = N @ De, De @ R
            A = NDe @ R
            for j, i in enumerate(active):
                A[j, j] = max(A[j, j] + mechs[i][2], 1e-3 * abs(A[j, j]))
            G = np.linalg.solve(A, NDe)
            C = De - DeR @ G
        else:
            C = De
        try:
            sol = np.linalg.solve(S @ C + E, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(S @ C + E, rhs, rcond=None)[0]
        ds = C @ sol[:, 1]
        lim = model.deta * max(abs(pm), 1.0)
        size = np.sqrt(ds @ ds)
        s = min(1.0, lim / size) if size > 0 else 1.0
        if room is not None:
            dm = meas @ ds
            if dm * s > room > 0:
                s = room / dm
        deps = sol[:, 0] + s * sol[:, 1]
        if not active:
            break
        lam = G @ deps
        j = int(np.argmin(lam))
        if lam[j] >= 0:
            break
        active = [i for i in active if i != active[j]]

    a = 1.0
    if not active:  # elastic trial: stop at first contact with a yield surface
        for i in range(len(f)):
            if model.yields(st.sig + De @ deps, st)[i] <= tol:
                continue
            lo = 1.0
            for _ in range(24):
                lo *= 0.5
                if model.yields(st.sig + De @ deps * lo, st)[i] < 0:
                    break
            else:
                lo = 0.0
            hi = 1.0
            for _ in range(30 if lo else 0):
                mid = 0.5 * (lo + hi)
                if model.yields(st.sig + De @ deps * mid, st)[i] < 0:
                    lo = mid
                else:
                    hi = mid
            a = min(a, hi if lo else 1.0)
    deps = deps * a
    st.sig = st.sig + C @ deps
    st.eps = st.eps + deps
    if active:
        for i, l in zip(active, lam):
            mechs[i][3](l)
    st.e = (1 + st.e0) * np.exp(-tr(st.eps)) - 1
    model.post(st, deps)
    model.correct(st, active)
    return s * a, "plastic" if active else "elastic", active


def step_cone(model, st, S, E, resid, drive, room, meas, follow=False):
    """Return mapping for a thin stress-ratio cone f = |s - p a| - w p = 0.

    The cone is much smaller than a useful stress step, so the loading
    direction n cannot be taken from the start of the step. It is solved from
    the END of the step by accelerated fixed-point iteration, with the terms that are
    coaxial with n moved to the left-hand side to make the iteration contract.
    """
    De = model.De(st)
    p = model.pmean(st.sig)
    lim = model.deta * max(p, model.pref_step)
    rhs = np.column_stack([resid, drive, np.zeros(4)])
    a0 = st.k["a"]
    w = model.width

    def solve(C, g):
        rhs[:, 2] = S @ g
        J = S @ C + E
        try:
            x = np.linalg.solve(J, rhs)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(J, rhs, rcond=None)[0]
        base = x[:, 0] + x[:, 2]
        jump, most = norm(C @ base - g), 2 * lim + norm(resid)
        if jump > most:  # nearly singular tangent: do not let it magnify the small corrections
            base = base * (most / jump)
        ds = C @ x[:, 1]
        size = np.sqrt(ds @ ds)
        fr = min(1.0, lim / size) if size > 0 else 1.0
        if room is not None:
            free = room - meas @ (C @ base - g)
            dm = meas @ ds
            if follow and dm < 0:
                # Unloading can pass a turning point of the strain: go on towards
                # the stress target. Elsewhere dm < 0 is real softening.
                fr = -min(-fr * dm, max(free, 0.0)) / dm
                return base - fr * x[:, 1], -fr
            if dm * fr > free:
                fr = max(free / dm, 0.0)
        return base + fr * x[:, 1], fr

    zero = np.zeros(4)
    deps, fr = solve(De, zero)
    trial = st.sig + De @ deps
    if model.yields(trial, st)[0] <= 0:
        st.sig, active = trial, []
    else:
        v = model.sdev(trial - model.pmean(trial) * a0)
        n = v / norm(v)
        warm = st.k.get("n")  # direction of the previous plastic step
        starts = [warm, n] if warm is not None and warm @ n > 0 else [n]
        last = None  # latest direction that gave plastic flow
        for n in starts:  # a stale direction can find no plastic flow: start again
            tries = []  # (direction, residual) pairs for the accelerated iteration
            for it in range(20):
                nf, r, H, apply, rdev, da = model.mech(0, st, n)
                dr = De @ r
                A = nf @ dr + H
                A = max(A, 0.02 * abs(nf @ dr), 1e-9)
                f0 = n @ (model.sdev(st.sig) - p * a0) - w * p
                nDe = nf @ De
                deps, fr = solve(De - np.outer(dr, nDe) / A, dr * (f0 / A))
                lam = (nDe @ deps + f0) / A
                if lam <= 0:
                    if last is None:
                        break
                    n = n + last[-1]  # overshot: go back towards the last good direction
                    n = n / norm(n)
                    continue
                last = (deps, fr, lam, dr, apply, n)
                tr_ = st.sig + De @ deps
                pn = max(model.pmean(tr_ - lam * dr), 1e-3)
                G2 = De[3, 3]
                v = model.sdev(tr_) - pn * a0 - lam * (G2 * (rdev - (rdev @ n) * n) + pn * (da - (da @ n) * n))
                v = model.sdev(v)  # rounding must not push the direction off the deviatoric plane
                nn = v / max(norm(v), 1e-14)
                err = norm(nn - n)
                if err < 5e-4:
                    break
                # Anderson acceleration: plain iteration diverges as H tends to zero
                tries = tries[-3:] + [(nn, nn - n)]
                n = nn
                if len(tries) > 1:
                    dF = np.column_stack([tries[-1][1] - q[1] for q in tries[:-1]])
                    dN = np.column_stack([tries[-1][0] - q[0] for q in tries[:-1]])
                    better = nn - dN @ np.linalg.lstsq(dF, tries[-1][1], rcond=1e-8)[0]
                    better = model.sdev(better)
                    better = better / max(norm(better), 1e-14)
                    if better @ nn > 0.9:
                        n = better
            if lam > 0:
                break
        if lam <= 0 and last is not None:
            deps, fr, lam, dr, apply, n = last
        if lam > 0:
            ds, before = De @ deps - lam * dr, st.k
            apply(lam)
            if not max(norm(ds), p * norm(st.k["a"] - a0)) < 10 * lim + norm(resid):
                # The tangent is singular here and the solution runs away. Step elastically.
                st.k, lam = before, 0.0
        if lam > 0:
            st.sig = st.sig + ds
            st.k = {**st.k, "n": n}
            active = [0]
        else:
            deps, fr = solve(De, zero)
            st.sig, active = st.sig + De @ deps, []
    st.eps = st.eps + deps
    st.e = (1 + st.e0) * np.exp(-tr(st.eps)) - 1
    model.post(st, deps)
    model.correct(st, active)
    return fr, "plastic" if active else "elastic", active


__all__ = ["P", "State", "Model", "surface", "step", "THETA", "C3", "I2", "invariants", "num_gradient"]
