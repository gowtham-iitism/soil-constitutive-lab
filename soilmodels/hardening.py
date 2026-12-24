"""Hardening Soil and Hardening Soil with small-strain stiffness."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, SQ2, dev, g_mohr_coulomb, invariants, num_gradient, tr


def _cap_for(par, contract, Ei):
    """alpha and cap modulus H that give Eoed and K0nc at sigma1 = pref.

    On the K0 line the total strain rate (1/Eoed, no lateral strain) and the
    stress rate (1, K0) are both known. What is left after the elastic strain
    and the strain of the shear surface must come from the cap: its direction
    fixes alpha and its size fixes H. Returns (alpha, H, True if attainable).
    """
    m = HardeningSoil(_internal=(1.5, par["Eoed"], Ei), _contract=contract, **par)
    pref, K0 = par["pref"], par["K0nc"]
    ds = np.array([K0, 1.0, K0, 0.0])
    st = m.start(pref * ds)
    left = np.array([0.0, 1 / par["Eoed"], 0.0, 0.0]) - np.linalg.solve(m.De(st), ds)
    n, r, H, _ = m.mech(0, st)
    left = left - r * max(n @ ds, 0.0) / H
    p, q = pref * (1 + 2 * K0) / 3, pref * (1 - K0)
    vol, shear = tr(left), left[1] - left[0]
    ok = vol > 0 and shear > 0
    vol = max(vol, 0.02 / par["Eoed"])
    alpha = np.sqrt(1.5 * q * vol / (p * max(shear, 1e-12)))
    ok, alpha = ok and 0.3 < alpha < 5.0, float(np.clip(alpha, 0.3, 5.0))
    pp = np.sqrt(p * p + (q / alpha) ** 2)
    load = (p * p + (q / alpha) ** 2) / (pref * pp)  # n : d(sigma) on the cap
    return alpha, float(load / (vol * m.fac(m.qt(st.sig)[2]))), ok


@lru_cache(maxsize=256)
def _calibrate(items, contract):
    """Internal parameters (alpha, H, E_i) for which normally consolidated soil
    returns the input Eoed and K0nc (oedometer, sigma1 = pref) and E50 (drained
    triaxial, sigma3 = pref), as asked for in Benz (2007), section 7.2.
    Also tells whether all three could be met."""
    from .labtests import Setup, run

    par = dict(items)

    def miss(x):
        """Error in ln E50 when E_i = E50 exp(x)."""
        alpha, H, _ = _cap_for(par, contract, par["E50"] * np.exp(x))
        m = HardeningSoil(_internal=(alpha, H, par["E50"] * np.exp(x)), _contract=contract, **par)
        half = 0.5 * float(m.qf(par["pref"]))
        t = run(m, Setup(test="txcd", sv0=par["pref"], strain=130 * half / par["E50"], fine=0.15))
        q, ea = t.sig[:, 1] - t.sig[:, 0], t.eps[:, 1]
        at = np.interp(half, q, ea) if q[-1] > half else ea[-1] * half / q[-1]
        return np.log(half / at / par["E50"])

    # E_i only where the cap can still supply the rest of the oedometer strain
    grid = np.linspace(np.log(0.8), np.log(40.0), 60)
    grid = [x for x in grid if _cap_for(par, contract, par["E50"] * np.exp(x))[2]] or [np.log(2 / (2 - par["Rf"]))]
    a, b = grid[0], grid[-1]
    x = float(np.clip(np.log(2.15), a, b))
    best, bestx, fa, fb = np.inf, x, None, None
    for _ in range(14):
        f = miss(x)
        if abs(f) < best:
            best, bestx = abs(f), x
        if best < 0.004 or b - a < 1e-3:
            break
        if f > 0:
            b, fb = x, f
        else:
            a, fa = x, f
        if fa is not None and fb is not None:
            x = a + (b - a) * float(np.clip(fa / (fa - fb), 0.1, 0.9))
        elif fb is None:
            x = b if b - a < 0.05 else min(a + max(-2 * f, 0.05), b)
        else:
            x = a if b - a < 0.05 else max(b - max(2 * f, 0.05), a)
        if x == bestx:
            break
    Ei = par["E50"] * np.exp(bestx)
    alpha, H, ok = _cap_for(par, contract, Ei)
    return (alpha, H, float(Ei)), ok and best < 0.05


class HardeningSoil(Model):
    key, name = "hs", "Hardening Soil (HS)"
    family = "Double hardening (shear + cap)"
    mech_names = ("shear surface", "cap", "Mohr–Coulomb failure")
    blurb = ("Two surfaces harden independently: a shear surface that opens up towards the Mohr–Coulomb failure surface as plastic shear strain grows, "
             "and a cap that is pushed outward by plastic compression. Stiffness depends on stress and differs for loading and unloading.")
    equations = [r"f_s=\frac{2}{E_i}\frac{q}{1-q/q_a}-\frac{2q}{E_{ur}}-\gamma^p=0,\quad q_a=q_f/R_f", r"f_c=\frac{q^2}{\alpha^2}+p'^2-p_p^2=0",
                 r"E_{50}=E_{50}^{ref}\left(\frac{c\cos\varphi+\sigma_3'\sin\varphi}{c\cos\varphi+p^{ref}\sin\varphi}\right)^m", r"\sin\psi_m=\frac{\sin\varphi_m-\sin\varphi_{cv}}{1-\sin\varphi_m\sin\varphi_{cv}}"]
    notes = ["Load–unload–reload in drained triaxial shows E₅₀ on loading and the stiffer Eᵤᵣ in the loop.",
             "Follow which surface is active: compression tests push the cap, triaxial shear opens the shear surface.",
             "E_i, α and the cap modulus are internal. They are solved for automatically so that tests on normally consolidated soil (OCR = 1) return your E₅₀, E_oed and K₀ⁿᶜ.",
             "With a high OCR the cap stays inactive and adds no strain, so the triaxial curve is stiffer than E₅₀ (about 15% with the default values)."]
    refs = ["Schanz, Vermeer & Bonnier (1999)"]
    params = [P("E50", "E₅₀ʳᵉᶠ (kPa)", 30000.0, 1000, 3e5, 1000), P("Eoed", "E_oedʳᵉᶠ (kPa)", 30000.0, 1000, 3e5, 1000), P("Eur", "Eᵤᵣʳᵉᶠ (kPa)", 90000.0, 3000, 1e6, 5000),
              P("m", "Stress exponent m", 0.5, 0.0, 1.0, 0.05), P("c", "Cohesion c′ (kPa)", 1.0, 0.0, 200, 1), P("phi", "Friction angle φ′ (°)", 35.0, 15, 48, 0.5), P("psi", "Dilation angle ψ (°)", 5.0, 0, 20, 0.5),
              P("nu", "νᵤᵣ", 0.2, 0.0, 0.35, 0.01, group="Advanced"), P("K0nc", "K₀ⁿᶜ", 0.43, 0.3, 0.8, 0.01, group="Advanced"), P("Rf", "Failure ratio R_f", 0.9, 0.5, 0.99, 0.01, group="Advanced"),
              P("pref", "Reference stress pʳᵉᶠ (kPa)", 100.0, 10, 500, 10, group="Advanced"), P("OCR", "Overconsolidation ratio (cap)", 1.0, 1.0, 20.0, 0.5)]

    contract = False  # HS: no plastic contraction in shear (sin psi_m >= 0)

    def __init__(self, _internal=None, _contract=None, **kw):
        self._internal = _internal
        if _contract is not None:
            self.contract = _contract
        super().__init__(**kw)

    def setup(self):
        q = self.p
        a = np.radians(q["phi"])
        self.sf, self.cf = np.sin(a), np.cos(a)
        self.ss = np.sin(np.radians(q["psi"]))
        self.scv = (self.sf - self.ss) / (1 - self.sf * self.ss)
        self.a = q["c"] * self.cf / self.sf
        self.den = q["c"] * self.cf + q["pref"] * self.sf
        base = {p_.key: q[p_.key] for p_ in HardeningSoil.params}
        base["OCR"] = 1.0
        internal, met = (self._internal, True) if self._internal else _calibrate(tuple(sorted(base.items())), self.contract)
        self.alpha, self.Hc, self.Ei = internal
        if not met:
            self.advice = "E₅₀, E_oed and K₀ⁿᶜ cannot all be met with this set of parameters, so the curves will not return your input values. Eᵤᵣ should be at least 2 to 3 times E₅₀, and K₀ⁿᶜ close to 1 − sin φ′."
        self.Mcs = 6 * self.scv / (3 - self.scv)

    # --- stress measures ------------------------------------------------------
    def qt(self, sig):
        """Equivalent triaxial-compression pair (q~, sigma3~)."""
        p, q, c3 = invariants(sig)
        qt = q / g_mohr_coulomb(c3, self.sf)
        return p, qt, p - qt / 3

    def fac(self, s3):
        q = self.p
        return np.maximum((q["c"] * self.cf + np.maximum(s3, 0.0) * self.sf) / self.den, 1e-3) ** q["m"]

    def qf(self, s3):
        return np.maximum((self.a + s3) * 2 * self.sf / (1 - self.sf), 1e-3)

    def hyper(self, q, s3):
        """Plastic shear strain mobilised by q~ at sigma3~."""
        m = self.fac(s3)
        Ei = self.Ei * m
        x = np.minimum(q / (self.qf(s3) / self.p["Rf"]), 0.9995)
        return 2 * q / (Ei * (1 - x)) - 2 * q / (self.p["Eur"] * m)

    def init(self, sig0):
        p, qt, s3 = self.qt(sig0)
        return 0.7, dict(gp=float(max(self.hyper(qt, s3), 0.0)) * (1 + 1e-6), pp=float(self.p["OCR"] * np.sqrt(p * p + (qt / self.alpha) ** 2)) * (1 + 1e-6), mc=False)

    def moduli(self, st):
        E = self.p["Eur"] * self.fac(self.qt(st.sig)[2])
        nu = self.p["nu"]
        return E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))

    def small_strain_factor(self, st):
        return 1.0

    def dilatancy(self, sm, eta):
        """sin psi_m from the mobilised friction sin phi_m and eta = q/p."""
        if sm >= self.scv or not self.contract:
            return 0.0 if sm < 0.75 * self.sf and not self.contract else max((sm - self.scv) / (1 - sm * self.scv), 0.0)
        # contraction after Li & Dafalias, Benz (2007) eqs. 7.39 and 7.40
        M, sm = self.Mcs, max(sm, 1e-6)
        ratio = eta * self.scv * (1 - sm) / (M * sm * (1 - self.scv))
        x = max((M * max(ratio, 1e-6) ** (1 / 15) - eta) / 10, 0.0)
        return -x / np.sqrt(1 + x * x)

    # --- yield surfaces: 0 shear, 1 cap, 2 Mohr-Coulomb failure --------------
    def fi(self, i, sig, k):
        p, q, s3 = self.qt(sig)
        if i == 0:
            return (self.hyper(q, s3) - k["gp"]) * self.p["E50"] / 3
        if i == 1:
            return (q * q / self.alpha**2 + p * p - k["pp"] ** 2) / (2 * k["pp"])
        return (q - self.qf(s3)) * (1 - self.sf)

    def yields(self, sig, st):
        return np.array([self.fi(i, sig, st.k) for i in range(3)])

    def select(self, active, st):
        return [i for i in active if i != 0] if 2 in active and self.fi(2, st.sig, st.k) > -0.02 * self.tol_rel * tr(st.sig) - 1e-3 else active

    def mech(self, i, st):
        k = st.k
        n = num_gradient(lambda s: self.fi(i, s, k), st.sig)
        if i == 1:
            rate = self.small_strain_factor(st) * tr(n) * self.Hc * self.fac(self.qt(st.sig)[2])

            def grow(lam):
                st.k = {**st.k, "pp": max(st.k["pp"] + lam * rate, 0.5)}

            return n, n, rate, grow
        p, q, s3 = self.qt(st.sig)
        sm = q / (2 * s3 + q + 2 * self.a)
        sd = self.dilatancy(sm, q / max(p + self.a, 1e-6))
        if i == 2:
            sd = self.ss
        d = dev(num_gradient(lambda s: self.qt(s)[1], st.sig))
        r = d - I2 * (2 * sd / (3 - sd))
        hi = self.small_strain_factor(st)
        H = hi * 6 / (3 - sd) * self.p["E50"] / 3 if i == 0 else 0.0

        def shear(lam):
            st.k = {**st.k, "gp": st.k["gp"] + lam * hi * 6 / (3 - sd)}

        return n, r, H, shear

    def surfaces(self, st, pmax):
        k = st.k
        P_ = np.linspace(-self.a, max(pmax, k["pp"]), 26)
        lo, hi = np.zeros_like(P_), 6 * self.sf / (3 - self.sf) * (P_ + self.a)
        fail = hi.copy()
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ins = self.hyper(mid, P_ - mid / 3) < k["gp"]
            lo, hi = np.where(ins, mid, lo), np.where(ins, hi, mid)
        g = g_mohr_coulomb(C3, self.sf)
        Pc = k["pp"] * np.sin(np.linspace(0, np.pi / 2, 18))
        return [surface("yield", "Shear hardening surface", P_, lo, g), surface("cap", "Cap", Pc, self.alpha * np.sqrt(np.maximum(k["pp"] ** 2 - Pc**2, 0)), g),
                surface("failure", "Mohr–Coulomb failure surface", P_, fail, g)]

    def internals(self, st):
        K, G = self.moduli(st)
        return {"Plastic shear strain γᵖ (%)": 100 * st.k["gp"], "Cap pressure pₚ (kPa)": st.k["pp"], "Elastic shear modulus G (MPa)": G / 1000}


def _mat(v):
    x = v[3] / SQ2
    return np.array([[v[0], x, 0.0], [x, v[1], 0.0], [0.0, 0.0, v[2]]])


class HSSmall(HardeningSoil):
    key, name = "hss", "HS-Small"
    blurb = ("Hardening Soil plus the very high stiffness of soil at tiny strains. The elastic shear modulus starts at G₀, decays with shear strain, and is "
             "restored at every load reversal, which gives hysteresis loops even inside the yield surfaces.")
    equations = HardeningSoil.equations[:2] + [r"G=G_0\left(\frac{2\gamma_{0.7}}{2\gamma_{0.7}+0.385\,\gamma_{hist}}\right)^2\ge G_{ur},\qquad \gamma_{hist}=\sqrt3\,\frac{\lVert\Delta\mathbf e\,\mathbf H\rVert}{\lVert\Delta\mathbf e\rVert}",
                                               r"d\gamma^p=h_i\,d\gamma^p_{HS},\quad dp_p=h_i\,dp_{p,HS},\qquad h_i=\left(\frac{G_{min}}{G_{ur}}\right)^{1+E_{ur}/E_i}",
                                               r"\tan\psi_m=-\tfrac{1}{10}\left(M e^{\frac{1}{15}\ln(p_{cs}/p)}-\eta\right)\quad(\varphi_m<\varphi_{cv})"]
    notes = ["Run small strain-controlled cycles (0.01–0.1 %) and look for hysteresis; repeat with HS to see none.",
             "The internal-variable view shows G jumping back to G₀ at each reversal.",
             "The strain history H is Benz's tensor. Each principal direction of the strain increment is checked for reversal on its own, so a change of direction erases only part of the memory.",
             "γ₀.₇ is doubled in all loading. In first loading, plastic hardening supplies the rest of the stiffness decay; h_i slows it down while the soil is still in its small-strain range.",
             "E_i, α and the cap modulus are found with the Hardening Soil model, so the extra small-strain stiffness leaves the measured E₅₀ about 4 to 12% above your input.",
             "This is the Mohr–Coulomb version. Benz's thesis also has a Matsuoka–Nakai version, which is stronger in plane strain."]
    refs = ["Benz (2007), Mitteilung 55, IGS, University of Stuttgart; Benz, Vermeer & Schwab (2009)", "Hardin & Drnevich (1972); Dos Santos & Correia (2001)"]
    params = HardeningSoil.params + [P("G0", "G₀ʳᵉᶠ (kPa)", 120000.0, 5000, 1e6, 5000), P("g07", "γ₀.₇ (%)", 0.015, 0.001, 0.1, 0.001)]
    contract = True
    paraelastic = True

    def setup(self):
        super().setup()
        self.Gur = self.p["Eur"] / (2 * (1 + self.p["nu"]))
        self.ratio0 = max(self.p["G0"] / self.Gur, 1.0)

    def init(self, sig0):
        # hist: strain history tensor; mult: G/Gur now; gm: lowest G/Gur of first loading
        e, k = super().init(sig0)
        return e, {**k, "hist": np.zeros((3, 3)), "mult": self.ratio0, "gm": self.ratio0}

    def moduli(self, st):
        nu = self.p["nu"]
        G = self.fac(self.qt(st.sig)[2]) * self.Gur * st.k["mult"]
        return 2 * G * (1 + nu) / (3 * (1 - 2 * nu)), G

    def small_strain_factor(self, st):
        return st.k["gm"] ** (1 + self.p["Eur"] / self.Ei)

    def _history(self, hist, deps):
        """History strain before and after an increment, and the updated tensor
        (Benz 2007, eqs. 6.1-6.7, with the sphere of size 100 of his Appendix A)."""
        de, V = np.linalg.eigh(_mat(dev(deps)))
        size = np.sqrt(de @ de)
        if size < 1e-14:
            return 0.0, 0.0, hist
        H = V.T @ hist @ V
        chi = np.diag(H)
        T = np.where(chi * de < 0, 10 / np.sqrt(np.maximum(chi + 100, 1.0)), 1.0)
        H = (H + 100 * np.eye(3)) * np.outer(T, T) - 100 * np.eye(3)
        old = np.diag(H).copy()
        H = H + np.diag(de)
        g = [np.sqrt(3 * ((de * c) @ (de * c))) / size for c in (old, np.diag(H))]
        return g[0], g[1], V @ H @ V.T

    def _mean(self, g1, g2, scale):
        """Mean G/Gur between two history strains (eq. 6.10, cut off at Gur)."""
        F, ref = self.ratio0, scale * self.p["g07"] / 100 / 0.385
        cut = (np.sqrt(F) - 1) * ref
        if g2 - g1 < 1e-12:
            return max(F / (1 + g1 / ref) ** 2, 1.0)
        area = [F * min(g, cut) / (1 + min(g, cut) / ref) + max(g - cut, 0.0) for g in (g1, g2)]
        return max((area[1] - area[0]) / (g2 - g1), 1.0)

    def look_ahead(self, st, deps):
        g1, g2, _ = self._history(st.k["hist"], deps)
        old, mult = st.k["mult"], self._mean(g1, g2, 2.0)
        st.k = {**st.k, "mult": mult, "gm": min(st.k["gm"], self._mean(g1, g2, 1.0))}
        return abs(mult - old) > 0.03 * old

    def post(self, st, deps):
        st.k = {**st.k, "hist": self._history(st.k["hist"], deps)[2]}
