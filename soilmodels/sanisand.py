"""SANISAND family: Dafalias & Manzari (2004) and SANISAND-MSf
(Yang, Taiebat & Dafalias 2022, Geotechnique 72(3), Tables 1-3)."""
from __future__ import annotations

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, PA, SQ23, SQ2, dev, elastic_matrix, g_argyris, norm, tr


def mac(x):
    return x if x > 0 else 0.0


def cube_trace(n):
    """tr(n^3) for a traceless Mandel vector."""
    return 3 * n[2] * (n[0] * n[1] - n[3] ** 2 / 2)


def square(n):
    t2 = n[3] ** 2 / 2
    return np.array([n[0] ** 2 + t2, n[1] ** 2 + t2, n[2] ** 2, n[3] * (n[0] + n[1])])


class Sanisand(Model):
    key, name = "dm04", "SANISAND (basic, DM04)"
    family = "Bounding surface, kinematic hardening"
    blurb = ("A narrow yield cone moves with the stress ratio inside three wider cones: bounding (peak), dilatancy (phase transformation) and critical. "
             "The distance from the cone to its image on the bounding surface sets the stiffness; the distance to the dilatancy surface sets contraction or dilation. "
             "The first two move with the state parameter ψ and merge with the critical surface at critical state.")
    equations = [r"f=\left[(\mathbf{s}-p\boldsymbol\alpha):(\mathbf{s}-p\boldsymbol\alpha)\right]^{1/2}-\sqrt{2/3}\,pm=0", r"M^b=M\exp(-n^b\psi),\qquad M^d=M\exp(n^d\psi)",
                 r"\dot{\boldsymbol\alpha}=\langle L\rangle\tfrac23h(\boldsymbol\alpha^b_\theta-\boldsymbol\alpha),\quad h=\frac{b_0}{(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n}",
                 r"D=A_0(1+\langle\mathbf z:\mathbf n\rangle)(\boldsymbol\alpha^d_\theta-\boldsymbol\alpha):\mathbf n,\quad\dot{\mathbf z}=-c_z\langle-\dot\varepsilon_v^p\rangle(z_{max}\mathbf n+\mathbf z)"]
    notes = ["Undrained cyclic: watch p′ fall cycle by cycle, then the butterfly loops of cyclic mobility.",
             "Known limitation: once the butterfly forms, strain amplitude stops growing. SANISAND-MSf was made to fix this.",
             "Set z_max = 0 to switch the fabric-dilatancy tensor off."]
    refs = ["Dafalias & Manzari (2004), J. Eng. Mech. 130(6)"]
    params = [P("e0", "Initial void ratio e₀", 0.80, 0.3, 1.2, 0.01), P("G0", "Elastic constant G₀", 125.0, 10, 500, 5), P("nu", "Poisson's ratio ν", 0.05, 0.0, 0.4, 0.01),
              P("M", "Critical ratio M", 1.25, 0.8, 1.7, 0.01), P("c", "Extension/compression ratio c", 0.712, 0.6, 1.0, 0.01), P("ec", "CSL e_ref", 0.934, 0.5, 1.3, 0.01), P("lc", "CSL λ꜀", 0.019, 0.0, 0.2, 0.005), P("xi", "CSL exponent ξ", 0.7, 0.1, 1.0, 0.05),
              P("m", "Yield cone size m", 0.01, 0.005, 0.1, 0.005, group="Advanced"), P("h0", "Hardening h₀", 7.05, 0.5, 30, 0.25), P("ch", "Hardening c_h", 0.968, 0.5, 1.2, 0.01), P("nb", "Bounding exponent nᵇ", 1.1, 0.0, 5.0, 0.1),
              P("A0", "Dilatancy A₀", 0.704, 0.0, 2.0, 0.05), P("nd", "Dilatancy exponent nᵈ", 3.5, 0.0, 8.0, 0.1), P("zmax", "Fabric z_max", 4.0, 0.0, 30.0, 0.5), P("cz", "Fabric rate c_z", 600.0, 0.0, 5000.0, 50.0)]
    tol_rel = 1e-6
    cone = True
    deta = 0.01
    pref_step = 2.0  # kPa; stops steps from vanishing as p goes to zero
    pmin = 0.2

    def init(self, sig0):
        p = tr(sig0) / 3
        r = dev(sig0) / p
        return self.p["e0"], dict(a=r, ain=r, z=np.zeros(4))

    def csl(self, p):
        return self.p["ec"] - self.p["lc"] * (p / PA) ** self.p["xi"]

    @property
    def width(self):
        return SQ23 * self.p["m"]

    pmean = staticmethod(lambda sig: tr(sig) / 3)
    sdev = staticmethod(dev)

    def _p(self, st):
        return max(tr(st.sig) / 3, self.pmin)

    def moduli(self, st):
        e, nu = st.e, self.p["nu"]
        G = self.p["G0"] * PA * (2.97 - e) ** 2 / (1 + e) * np.sqrt(self._p(st) / PA)
        return 2 * (1 + nu) * G / (3 * (1 - 2 * nu)), G

    def yields(self, sig, st):
        p = tr(sig) / 3
        v = sig - p * I2 - p * st.k["a"]
        return np.array([np.sqrt(v @ v) - SQ23 * self.p["m"] * p])

    def ratios(self, st):
        psi = st.e - float(self.csl(self._p(st)))
        return psi, self.p["M"] * np.exp(-self.p["nb"] * psi), self.p["M"] * np.exp(self.p["nd"] * psi)

    def _geometry(self, st, n):
        k, q = st.k, self.p
        p = self._p(st)
        if (k["a"] - k["ain"]) @ n < 0:  # load reversal: remember where it began
            k = {**k, "ain": k["a"]}
        c3 = min(max(np.sqrt(6.0) * cube_trace(n), -1.0), 1.0)
        return p, c3, g_argyris(c3, q["c"]), k

    def flow_dev(self, n, c3, g):
        c = self.p["c"]
        B = 1 + 1.5 * (1 - c) / c * g * c3
        C = 3 * np.sqrt(1.5) * (1 - c) / c * g
        return B * n - C * (square(n) - I2 / 3)

    def mech(self, i, st, n):
        q = self.p
        p, c3, g, k = self._geometry(st, n)
        a, m = k["a"], q["m"]
        _, Mb, Md = self.ratios(st)
        ab, ad = SQ23 * (g * Mb - m), SQ23 * (g * Md - m)
        an = a @ n
        b0 = q["G0"] * q["h0"] * max(1 - q["ch"] * st.e, 0.01) / np.sqrt(p / PA)
        h = b0 / max((a - k["ain"]) @ n, 1e-5)
        D = q["A0"] * (1 + mac(k["z"] @ n)) * (ad - an)
        D = self._limit(D, p)
        nf = n - I2 * (an + SQ23 * m) / 3
        rdev = self.flow_dev(n, c3, g)
        r = rdev + I2 * D / 3
        da = 2 / 3 * h * (ab * n - a)

        def apply(lam):
            s = k
            x = q["cz"] * mac(-lam * D)
            z = s["z"] + (1 - np.exp(-x)) * (-q["zmax"] * n - s["z"])
            st.k = {**s, "a": s["a"] + lam * da, "z": z}

        return nf, r, p * (da @ n), apply, rdev, da

    def _limit(self, D, p):
        """Fade contraction out as p' approaches the numerical floor."""
        return D * min(1.0, max(p / self.pmin - 1, 0.0)) if D > 0 else D

    def correct(self, st, active):
        p = tr(st.sig) / 3
        if p < self.pmin:
            p = self.pmin
            st.sig = dev(st.sig) + p * I2
        r = dev(st.sig) / p
        v = r - st.k["a"]
        d, rad = norm(v), SQ23 * self.p["m"]
        if d > rad:
            st.sig = p * (I2 + st.k["a"] + v / d * rad)

    def surfaces(self, st, pmax):
        q = self.p
        _, Mb, Md = self.ratios(st)
        P_ = np.linspace(0, pmax, 8)
        g = g_argyris(C3, q["c"])
        return [surface("yield", "Yield cone", P_, q["m"] * P_, None, st.k["a"]), surface("bounding", "Bounding surface", P_, Mb * P_, g), surface("dilatancy", "Dilatancy surface", P_, Md * P_, g), surface("critical", "Critical state surface", P_, q["M"] * P_, g)]

    def internals(self, st):
        psi, Mb, Md = self.ratios(st)
        return {"State parameter ψ": psi, "Bounding ratio Mᵇ": Mb, "Dilatancy ratio Mᵈ": Md, "Fabric magnitude |z|": norm(st.k["z"])}


class SanisandMSf(Sanisand):
    key, name = "msf", "SANISAND-MSf (advanced cyclic)"
    blurb = ("DM04 with two additions for cyclic loading. A memory surface stiffens loading inside the stress-ratio range already experienced, which slows pore pressure build-up. "
             "A semifluidised state variable ℓ softens the soil when p′ is below about 10 kPa, so shear strain keeps growing after liquefaction, as in tests.")
    equations = Sanisand.equations[:2] + [r"h=\frac{b_0}{(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n}\exp\left[\frac{\mu_0}{\|\boldsymbol\alpha_{in}\|^u+\epsilon}\left(\frac{b^M}{b_{ref}}\right)^w\right]",
                                          r"\dot\ell=\langle L\rangle\,c_\ell\langle1-p_r\rangle(1-\ell)^{n_\ell}-c_r\ell|\dot\varepsilon_v|,\quad p_r=p/p_{th}", r"(h_0,A_0)=(h_0',A_0')\left[(1-\langle1-p_r\rangle)^{x\ell}+f_\ell\right]"]
    notes = ["Run the same undrained cyclic test with DM04 and MSf in Compare mode: number of cycles to liquefaction, then strain growth afterwards.",
             "The memory surface is drawn in the stress-ratio plane. It grows with loading and collapses during dilation.",
             "Set μ₀ = 0 to remove the memory surface effect and x = 0 to remove the semifluidised state."]
    refs = ["Yang, Taiebat & Dafalias (2022), Géotechnique 72(3), 227–246", "Barrero, Taiebat & Dafalias (2020)", "Liu, Abell, Diambra & Pisanò (2019)"]
    _d = dict(e0=0.65, G0=125.0, nu=0.05, M=1.26, c=0.735, ec=0.78, lc=0.0287, xi=0.7, m=0.01, h0=4.0, ch=0.968, nb=0.6, A0=0.626, nd=2.5, zmax=15.0, cz=2000.0)
    params = [P(**{**p.__dict__, "default": v}) for p, v in zip(Sanisand.params, _d.values(), strict=True)] + [
        P("ng", "Lode exponent n_g", 0.9, 0.0, 1.5, 0.05), P("mu0", "Memory surface μ₀", 4.08, 0.0, 20.0, 0.2), P("u", "Memory surface u", 0.96, 0.1, 2.0, 0.02),
        P("cl", "Semifluidised rate c_ℓ", 35.0, 0.0, 200.0, 5.0), P("x", "Semifluidised strength x", 3.5, 0.0, 8.0, 0.25), P("cr", "Recovery rate c_r", 0.0, 0.0, 1000.0, 10.0),
        P("pth", "Threshold p_th (kPa)", 10.0, 1.0, 30.0, 1.0, group="Advanced")]
    assert list(_d) == [p.key for p in Sanisand.params]

    def init(self, sig0):
        e, k = super().init(sig0)
        return e, {**k, "aM": k["a"], "mM": 0.0, "l": 0.0}

    def mech(self, i, st, n):
        q = self.p
        p, c3, g, k = self._geometry(st, n)
        a, m, c = k["a"], q["m"], q["c"]
        _, Mb, Md = self.ratios(st)
        ab, ad = SQ23 * (g * Mb - m), SQ23 * (g * Md - m)
        an = a @ n
        gn = g ** (-q["ng"])
        pr = p / q["pth"]
        soft = (1 - mac(1 - pr)) ** (q["x"] * k["l"]) + 0.01
        b0 = q["G0"] * q["h0"] * soft * gn * max(1 - q["ch"] * st.e, 0.01) / np.sqrt(p / PA)
        bref = SQ23 * ((g + g_argyris(-c3, c)) * Mb - 2 * m)
        image = k["aM"] @ n + SQ23 * k["mM"]
        bM = mac(image - an)
        expo = q["mu0"] / (norm(k["ain"]) ** q["u"] + 0.01) * (bM / bref) ** 2
        h = b0 / max((a - k["ain"]) @ n, 1e-5) * np.exp(min(expo, 25.0))
        D = q["A0"] * soft * gn * (1 + mac(k["z"] @ n)) * (ad - an)
        D = self._limit(D, p)
        # deviatoric flow direction interpolated between n and R'
        na = norm(a)
        if na > 1e-9:
            ga = g_argyris(min(max(np.sqrt(6.0) * cube_trace(a / na), -1), 1), c)
            ba = SQ23 * (ga * Mb - m)
            x2 = (mac(ba - na) / ba) ** 2
        else:
            x2 = 1.0
        Rp = self.flow_dev(n, c3, g)
        rdev = x2 * n + (1 - x2) * Rp / norm(Rp)
        r = rdev + I2 * D / 3
        nf = n - I2 * (an + SQ23 * m) / 3
        da = 2 / 3 * h * (ab * n - a)

        def apply(lam):
            s = k
            y = q["cz"] * mac(-lam * D)
            z = s["z"] + (1 - np.exp(-y)) * (-q["zmax"] * n - s["z"])
            anew = s["a"] + lam * da
            # memory surface; the stiff shrinking term (zeta = 1e-5) is integrated exactly
            aMt = s["aM"] + SQ23 * s["mM"] * n
            xb = ab - aMt @ n
            two = 2.0 if xb >= 0 else 1.0
            aM = s["aM"] + lam * 2 / 3 * h / two * (ab * n - aMt)
            mM = s["mM"] + lam * SQ23 * h / two * mac(xb)
            shrink = mM * (1 - np.exp(-lam * abs(xb) * mac(-D) / (1e-5 * two)))
            mM, aM = mM - shrink, aM + SQ23 * shrink * n
            gap = anew @ n - (aM @ n + SQ23 * mM)  # keep alpha inside or on the surface
            if gap > 0:
                aM, mM = aM + 0.5 * gap * n, mM + 0.5 * gap / SQ23
            l = min(s["l"] + lam * q["cl"] * mac(1 - pr) * (1 - s["l"]) ** 8, 1.0)
            st.k = {**s, "a": anew, "z": z, "aM": aM, "mM": mM, "l": l}

        return nf, r, p * (da @ n), apply, rdev, da

    def post(self, st, deps):
        if self.p["cr"] > 0:
            st.k = {**st.k, "l": st.k["l"] * np.exp(-self.p["cr"] * abs(tr(deps)))}

    def surfaces(self, st, pmax):
        s = super().surfaces(st, pmax)
        P_ = np.linspace(0, pmax, 8)
        return s + [surface("memory", "Memory surface", P_, (st.k["mM"] + self.p["m"]) * P_, None, st.k["aM"])]

    def internals(self, st):
        return {**super().internals(st), "Memory surface size mᴹ": st.k["mM"], "Strain liquefaction factor ℓ": st.k["l"]}


__all__ = ["Sanisand", "SanisandMSf", "mac", "SQ2", "elastic_matrix"]
