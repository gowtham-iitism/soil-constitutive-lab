"""Hardening Soil and Hardening Soil with small-strain stiffness."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, dev, g_mohr_coulomb, invariants, norm, num_gradient, tr


@lru_cache(maxsize=256)
def _calibrate_cap(items):
    """Cap shape alpha and hardening modulus so that a virgin oedometer test
    returns the requested Eoed and K0nc at sigma1 = pref (c = 0 path)."""
    from .labtests import Setup, run

    par = dict(items)
    pref, K0, Eo, Eur, nu = par["pref"], par["K0nc"], par["Eoed"], par["Eur"], par["nu"]
    pp, qq = (1 + 2 * K0) / 3, 1 - K0
    e1, e3 = (1 - 2 * nu * K0) / Eur, (K0 - nu * (1 + K0)) / Eur
    ratio = (1 / Eo - e1) / (-e3 if abs(e3) > 1e-12 else -1e-12)
    # closed-form start: cap mechanism alone
    x = (2 * pp / 3) * (ratio - 1) / (qq * (ratio + 2))
    alpha = 1 / np.sqrt(x) if x > 0.05 else 1.5
    lam2p = (1 / Eo - e1) - 2 * e3
    pcap = np.sqrt(pp**2 + qq**2 / alpha**2)
    H = max(pcap / max(lam2p, 1e-9) / (pcap ** par["m"]), Eo * 0.2)
    v = np.log([alpha, H])

    def miss(v):
        m = HardeningSoil(_cap=tuple(np.exp(v)), **{k: w for k, w in par.items()})
        r = run(m, Setup(test="oed", sv0=0.4 * pref, K0=K0, smax=1.1 * pref, fine=0.5))
        s1, s3, ey = r.sig[:, 1], r.sig[:, 0], r.eps[:, 1]
        i, j = np.searchsorted(s1, [0.9 * pref, 1.08 * pref])
        E = (s1[j] - s1[i]) / (ey[j] - ey[i])
        return np.array([np.log(E / Eo), (s3[j] - s3[i]) / (s1[j] - s1[i]) - K0])

    best, bestv = None, v
    for _ in range(7):
        f = miss(v)
        err = np.abs(f).max()
        if best is None or err < best:
            best, bestv = err, v
        if err < 0.01:
            break
        J = np.column_stack([(miss(v + d) - f) / 0.05 for d in (np.array([0.05, 0]), np.array([0, 0.05]))])
        dv = np.linalg.lstsq(J, -f, rcond=None)[0]
        v = np.clip(v + np.clip(dv, -0.5, 0.5), np.log([0.3, 0.05 * Eo]), np.log([5.0, 100 * Eo]))
    return tuple(np.exp(bestv))


class HardeningSoil(Model):
    key, name = "hs", "Hardening Soil (HS)"
    family = "Double hardening (shear + cap)"
    mech_names = ("shear surface", "cap", "Mohr–Coulomb failure")
    blurb = ("Two surfaces harden independently: a shear surface that opens up towards the Mohr–Coulomb failure surface as plastic shear strain grows, "
             "and a cap that is pushed outward by plastic compression. Stiffness depends on stress and differs for loading and unloading.")
    equations = [r"f_s=\frac{2}{E_i}\frac{q}{1-q/q_a}-\frac{2q}{E_{ur}}-\gamma^p=0,\quad E_i=\frac{2E_{50}}{2-R_f}", r"f_c=\frac{q^2}{\alpha^2}+p'^2-p_p^2=0",
                 r"E_{50}=E_{50}^{ref}\left(\frac{c\cos\varphi+\sigma_3'\sin\varphi}{c\cos\varphi+p^{ref}\sin\varphi}\right)^m", r"\sin\psi_m=\frac{\sin\varphi_m-\sin\varphi_{cv}}{1-\sin\varphi_m\sin\varphi_{cv}}"]
    notes = ["Load–unload–reload in drained triaxial shows E₅₀ on loading and the stiffer Eᵤᵣ in the loop.",
             "Follow which surface is active: compression tests push the cap, triaxial shear opens the shear surface.",
             "E₅₀ belongs to the shear surface alone. At OCR = 1 the cap yields as well and adds strain, so the E₅₀ read off the curve is about 12% below the input; from OCR = 2 upwards the two agree.",
             "α and the cap modulus are found automatically so that the oedometer test returns your E_oed and K₀ⁿᶜ."]
    refs = ["Schanz, Vermeer & Bonnier (1999)"]
    params = [P("E50", "E₅₀ʳᵉᶠ (kPa)", 30000.0, 1000, 3e5, 1000), P("Eoed", "E_oedʳᵉᶠ (kPa)", 30000.0, 1000, 3e5, 1000), P("Eur", "Eᵤᵣʳᵉᶠ (kPa)", 90000.0, 3000, 1e6, 5000),
              P("m", "Stress exponent m", 0.5, 0.0, 1.0, 0.05), P("c", "Cohesion c′ (kPa)", 1.0, 0.0, 200, 1), P("phi", "Friction angle φ′ (°)", 35.0, 15, 48, 0.5), P("psi", "Dilation angle ψ (°)", 5.0, 0, 20, 0.5),
              P("nu", "νᵤᵣ", 0.2, 0.0, 0.35, 0.01, group="Advanced"), P("K0nc", "K₀ⁿᶜ", 0.43, 0.3, 0.8, 0.01, group="Advanced"), P("Rf", "Failure ratio R_f", 0.9, 0.5, 0.99, 0.01, group="Advanced"),
              P("pref", "Reference stress pʳᵉᶠ (kPa)", 100.0, 10, 500, 10, group="Advanced"), P("OCR", "Overconsolidation ratio (cap)", 1.0, 1.0, 20.0, 0.5)]

    def __init__(self, _cap=None, **kw):
        self._cap = _cap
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
        self.alpha, self.Hc = self._cap or _calibrate_cap(tuple(sorted(base.items())))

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
        Ei = 2 * self.p["E50"] * m / (2 - self.p["Rf"])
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
            p = tr(st.sig) / 3
            rate = tr(n) * self.Hc * (k["pp"] / self.p["pref"]) ** self.p["m"]

            def grow(lam):
                st.k = {**st.k, "pp": max(st.k["pp"] + lam * rate, 0.5)}

            return n, n, rate, grow
        p, q, s3 = self.qt(st.sig)
        sm = q / (2 * s3 + q + 2 * self.a)
        sd = 0.0 if sm < 0.75 * self.sf else max((sm - self.scv) / (1 - sm * self.scv), 0.0)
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


class HSSmall(HardeningSoil):
    key, name = "hss", "HS-Small"
    blurb = ("Hardening Soil plus the very high stiffness of soil at tiny strains. The elastic shear modulus starts at G₀, decays with shear strain, and is "
             "restored at every load reversal, which gives hysteresis loops even inside the yield surfaces.")
    equations = HardeningSoil.equations[:2] + [r"G_s=\frac{G_0}{1+0.385\,\gamma/\gamma_{0.7}},\qquad G_t=\frac{G_0}{(1+0.385\,\gamma/\gamma_{0.7})^2}\ge G_{ur}", r"\text{after a reversal: }\gamma_{0.7}\rightarrow2\gamma_{0.7}\ \text{(Masing)}"]
    notes = ["Run small strain-controlled cycles (0.01–0.1 %) and look for hysteresis; repeat with HS to see none.",
             "The internal-variable view shows G jumping back to G₀ at each reversal.",
             "Teaching version: strain history uses the last reversal point plus the virgin curve (extended Masing rules), a scalar simplification of Benz's strain-history tensor. Shear hardening is multiplied by (Gₘ/Gᵤᵣ)^(1+Eᵤᵣ/2E₅₀), Gₘ being the lowest tangent modulus so far, so that plastic strain does not mask G₀. That factor is written from memory of Benz's thesis and has not been checked against it."]
    refs = ["Benz (2007); Benz, Vermeer & Schwab (2009)", "Hardin & Drnevich (1972); Dos Santos & Correia (2001)"]
    params = HardeningSoil.params + [P("G0", "G₀ʳᵉᶠ (kPa)", 120000.0, 5000, 1e6, 5000), P("g07", "γ₀.₇ (%)", 0.015, 0.001, 0.1, 0.001)]

    def init(self, sig0):
        e, k = super().init(sig0)
        return e, {**k, "er": np.zeros(4), "fac2": 1.0, "gmax": 0.0, "gh": 0.0}

    def moduli(self, st):
        q = self.p
        f = self.fac(self.qt(st.sig)[2])
        Gur = q["Eur"] / (2 * (1 + q["nu"]))
        x = 0.385 * st.k["gh"] / (st.k["fac2"] * q["g07"] / 100)
        G = f * max(q["G0"] / (1 + x) ** 2, Gur)
        return 2 * G * (1 + q["nu"]) / (3 * (1 - 2 * q["nu"])), G

    def small_strain_factor(self, st):
        """Faster shear hardening while the soil is still in its small-strain range."""
        q = self.p
        Gur = q["Eur"] / (2 * (1 + q["nu"]))
        Gm = max(q["G0"] / (1 + 0.385 * st.k["gmax"] / (q["g07"] / 100)) ** 2, Gur)
        return (Gm / Gur) ** (1 + q["Eur"] / (2 * q["E50"]))

    def post(self, st, deps):
        k = st.k
        en, de = dev(st.eps), dev(deps)
        er, f2, gm = k["er"], k["fac2"], k["gmax"]
        if (en - de - er) @ de < 0 and norm(en - de - er) > 1e-9:  # reversal
            er, f2 = en - de, 2.0
        full = np.sqrt(1.5) * norm(en)
        if full >= gm:
            gm = full
            if f2 > 1 and np.sqrt(1.5) * norm(en - er) > full:  # back on the virgin curve
                er, f2 = np.zeros(4), 1.0
        st.k = {**k, "er": er, "fac2": f2, "gmax": gm, "gh": np.sqrt(1.5) * norm(en - er)}
