"""Elastic - (mostly) perfectly plastic models: Tresca, Mohr-Coulomb,
Drucker-Prager, Matsuoka-Nakai and Lade-Duncan."""
from __future__ import annotations

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, SQ3, cone_ratio, dev, g_mohr_coulomb, invariants, norm, num_gradient

ELASTIC = [
    P("E", "Young's modulus E (kPa)", 20000.0, 500, 5e5, 1000),
    P("nu", "Poisson's ratio ν", 0.3, 0.0, 0.49, 0.01),
]


class _Perfect(Model):
    family = "Elastic – perfectly plastic"

    def moduli(self, st):
        E, nu = self.p["E"], self.p["nu"]
        return E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))

    def yields(self, sig, st):
        return np.array([self.f(sig, st)])

    def mech(self, i, st):
        n = num_gradient(lambda s: self.f(s, st), st.sig)
        return n, self.flow(st, n), 0.0, lambda lam: None


def _mc_f(sig, sinphi, k):
    """sigma1 - sigma3 - (sigma1 + sigma3) sin(phi) - k."""
    p, q, c3 = invariants(sig)
    th = np.arccos(c3) / 3
    a, b = 2 * q / 3 * np.cos(th), 2 * q / 3 * np.cos(th + 2 * np.pi / 3)
    return a - b - (2 * p + a + b) * sinphi - k


class MohrCoulomb(_Perfect):
    key, name = "mc", "Mohr–Coulomb"
    blurb = ("Shear strength grows with normal stress. The yield surface is a fixed irregular hexagonal cone: "
             "the stress point moves elastically inside it and can only slide along it once it arrives.")
    equations = [r"f=(\sigma_1-\sigma_3)-(\sigma_1+\sigma_3)\sin\varphi-2c\cos\varphi=0", r"g=(\sigma_1-\sigma_3)-(\sigma_1+\sigma_3)\sin\psi"]
    notes = ["Watch the volume change: with ψ > 0 dilation never stops, which is unrealistic at large strain.",
             "Run undrained triaxial with ψ > 0: strength keeps growing. Set ψ = 0 for undrained effective-stress analysis."]
    refs = ["Coulomb (1776); Mohr (1900)"]
    params = [P("phi", "Friction angle φ′ (°)", 30.0, 1, 50, 0.5), P("c", "Cohesion c′ (kPa)", 5.0, 0, 500, 1), P("psi", "Dilation angle ψ (°)", 5.0, 0, 30, 0.5)] + ELASTIC

    def setup(self):
        self.sp, self.ss = np.sin(np.radians(self.p["phi"])), np.sin(np.radians(self.p["psi"]))
        self.k = 2 * self.p["c"] * np.cos(np.radians(self.p["phi"]))

    def f(self, sig, st):
        return _mc_f(sig, self.sp, self.k)

    def flow(self, st, n):
        return num_gradient(lambda s: _mc_f(s, self.ss, 0.0), st.sig)

    def surfaces(self, st, pmax):
        a = self.k / (2 * self.sp)
        P_ = np.linspace(-a, pmax, 14)
        return [surface("yield", "Yield = failure surface", P_, 6 * self.sp / (3 - self.sp) * (P_ + a), g_mohr_coulomb(C3, self.sp))]


class Tresca(_Perfect):
    key, name = "tresca", "Tresca"
    blurb = ("Maximum shear stress criterion: strength does not depend on mean stress. The surface is a regular hexagonal prism "
             "along the hydrostatic axis. Used for saturated clay in undrained (total stress, φ = 0) analysis.")
    equations = [r"f=(\sigma_1-\sigma_3)-2s_u=0"]
    notes = ["Compare with Mohr–Coulomb at two confining stresses: only Tresca gives the same strength.",
             "This is a total-stress model, so read p as total mean stress and ignore pore pressure."]
    refs = ["Tresca (1864)"]
    params = [P("su", "Undrained shear strength sᵤ (kPa)", 50.0, 1, 1000, 1), P("E", "Undrained modulus Eᵤ (kPa)", 20000.0, 500, 5e5, 1000), P("nu", "Poisson's ratio ν", 0.49, 0.0, 0.495, 0.005)]

    def f(self, sig, st):
        return _mc_f(sig, 0.0, 2 * self.p["su"])

    def flow(self, st, n):
        return n

    def surfaces(self, st, pmax):
        P_ = np.linspace(0, pmax, 8)
        return [surface("yield", "Yield = failure surface", P_, np.full(8, 2 * self.p["su"]), g_mohr_coulomb(C3, 0.0))]


class DruckerPrager(_Perfect):
    key, name = "dp", "Drucker–Prager"
    blurb = ("A smooth circular cone, the pressure-dependent extension of von Mises. It is easy to compute, but a circle can match the "
             "Mohr–Coulomb hexagon at only one Lode angle, so the choice of matching point controls the strength.")
    equations = [r"f=q-Mp'-k=0", r"M_{TXC}=\frac{6\sin\varphi}{3-\sin\varphi},\quad M_{TXE}=\frac{6\sin\varphi}{3+\sin\varphi},\quad M_{PS}=\frac{3\sqrt3\,\tan\varphi}{\sqrt{9+12\tan^2\varphi}}"]
    notes = ["Match in compression, then run triaxial extension: the strength is badly overestimated.",
             "The π-plane view shows the reference Mohr–Coulomb hexagon with the chosen circle."]
    refs = ["Drucker & Prager (1952)"]
    params = [P("phi", "Friction angle φ′ (°)", 30.0, 1, 45, 0.5), P("c", "Cohesion c′ (kPa)", 5.0, 0, 500, 1),
              P("match", "Match Mohr–Coulomb at", "Triaxial compression", choices=("Triaxial compression", "Triaxial extension", "Plane strain")),
              P("psi", "Dilation angle ψ (°)", 5.0, 0, 30, 0.5)] + ELASTIC

    def _cone(self, deg):
        a = np.radians(deg)
        s, t = np.sin(a), np.tan(a)
        m = self.p["match"]
        if m == "Plane strain":
            d = np.sqrt(9 + 12 * t * t)
            return 3 * SQ3 * t / d, 3 * SQ3 / d
        den = 3 - s if m == "Triaxial compression" else 3 + s
        return 6 * s / den, 6 * np.cos(a) / den

    def setup(self):
        self.M, kc = self._cone(self.p["phi"])
        self.k = kc * self.p["c"]
        self.Mpsi = self._cone(self.p["psi"])[0]

    def f(self, sig, st):
        p, q, _ = invariants(sig)
        return q - self.M * p - self.k

    def flow(self, st, n):
        return dev(n) - I2 * self.Mpsi / 3

    def surfaces(self, st, pmax):
        s = np.sin(np.radians(self.p["phi"]))
        a = self.k / self.M
        P_ = np.linspace(-a, pmax, 12)
        P2 = np.linspace(-self.p["c"] / np.tan(np.radians(self.p["phi"])), pmax, 12)
        return [surface("yield", "Yield = failure surface", P_, self.M * (P_ + a)),
                surface("ref", "Mohr–Coulomb (reference)", P2, 6 * s / (3 - s) * (P2 - P2[0]), g_mohr_coulomb(C3, s))]


class _SmoothCone(_Perfect):
    """Matsuoka-Nakai / Lade-Duncan cones with optional friction hardening."""

    family = "Smooth cone, perfectly plastic or friction hardening"
    kind = ""
    params = [P("phi", "Friction angle φ′ in triaxial compression (°)", 33.0, 5, 50, 0.5), P("c", "Cohesion c′ (kPa)", 0.0, 0, 200, 1),
              P("psi", "Dilation angle at failure ψ (°)", 5.0, 0, 30, 0.5),
              P("A", "Hardening constant A (0 = perfectly plastic)", 0.002, 0, 0.05, 0.001, "sin φₘ grows hyperbolically with plastic shear strain; A is the strain at half of the growth."),
              ] + ELASTIC

    def K(self, s):
        return (9 - s * s) / (1 - s * s) if self.kind == "mn" else (3 - s) ** 3 / ((1 + s) * (1 - s) ** 2)

    def setup(self):
        self.sf = np.sin(np.radians(self.p["phi"]))
        self.ss = np.sin(np.radians(self.p["psi"]))
        self.scv = (self.sf - self.ss) / (1 - self.sf * self.ss)
        self.a = self.p["c"] / np.tan(np.radians(self.p["phi"]))

    def _mob(self, sig):
        """sin of the mobilised friction angle on this cone (bisection)."""
        lo, hi = 1e-4, 0.999
        for _ in range(40):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if self._f(sig, m) > 0 else (lo, m)
        return hi

    def init(self, sig0):
        return 0.7, dict(kap=0.0, s0=min(max(self._mob(sig0) + 1e-3, 0.03), self.sf))

    def sm(self, k):
        A = self.p["A"]
        return self.sf if A <= 0 else k["s0"] + (self.sf - k["s0"]) * k["kap"] / (A + k["kap"])

    def _f(self, sig, s):
        p, q, c3 = invariants(sig)
        p = p + self.a
        i3 = p**3 - p * q * q / 3 + 2 * q**3 * c3 / 27
        top = 3 * p * (3 * p * p - q * q / 3) if self.kind == "mn" else 27 * p**3
        k = self.K(s)
        return (top - k * i3) / (k * np.maximum(p, 0.1) ** 2)

    def f(self, sig, st):
        return self._f(sig, self.sm(st.k))

    def mech(self, i, st):
        k = st.k
        n = num_gradient(lambda s: self.f(s, st), st.sig)
        d = dev(n)
        s = self.sm(k)
        sd = (s - self.scv) / (1 - s * self.scv)  # Rowe stress-dilatancy
        r = np.sqrt(1.5) * d / norm(d) - I2 * (2 * sd / (3 - sd))
        H = 0.0
        A = self.p["A"]
        if A > 0:
            ds = (self.sf - k["s0"]) * A / (A + k["kap"]) ** 2
            H = -(self._f(st.sig, s + 1e-6) - self._f(st.sig, s - 1e-6)) / 2e-6 * ds

        def apply(lam):
            st.k = {**st.k, "kap": max(st.k["kap"] + lam, 0.0)}

        return n, r, H, apply

    def surfaces(self, st, pmax):
        P_ = np.linspace(-self.a, pmax, 12)
        out = []
        for sid, nm, s in (("yield", "Yield surface", self.sm(st.k)), ("failure", "Failure surface", self.sf)):
            if sid == "failure" and self.p["A"] <= 0:
                continue
            eta = cone_ratio(C3, self.K(s), self.kind)
            out.append(surface(sid, nm, P_, eta[0] * (P_ + self.a), eta / eta[0]))
        P2 = P_
        out.append(surface("ref", "Mohr–Coulomb (reference)", P2, 6 * self.sf / (3 - self.sf) * (P2 + self.a), g_mohr_coulomb(C3, self.sf)))
        return out

    def internals(self, st):
        return {"Mobilised friction angle φₘ (°)": np.degrees(np.arcsin(self.sm(st.k))), "Plastic shear strain (%)": 100 * st.k["kap"]}


class MatsuokaNakai(_SmoothCone):
    key, name, kind = "mn", "Matsuoka–Nakai", "mn"
    blurb = ("Built on the spatially mobilised plane. The smooth cone touches all six corners of the Mohr–Coulomb hexagon, so it has the same "
             "strength in triaxial compression and extension and adds the measured effect of the intermediate principal stress in between.")
    equations = [r"\frac{I_1I_2}{I_3}=\frac{9-\sin^2\varphi}{1-\sin^2\varphi}", r"\sin\varphi_m=\sin\varphi_0+(\sin\varphi-\sin\varphi_0)\frac{\varepsilon_q^p}{A+\varepsilon_q^p}"]
    notes = ["Run the true triaxial test at b = 0, 0.5 and 1 and compare the strengths with Mohr–Coulomb and Lade–Duncan."]
    refs = ["Matsuoka & Nakai (1974)"]


class LadeDuncan(_SmoothCone):
    key, name, kind = "ld", "Lade–Duncan", "ld"
    blurb = ("An empirical criterion from cubical triaxial tests on sand. It meets Mohr–Coulomb in triaxial compression only and lies outside "
             "it everywhere else, giving a higher friction angle in plane strain and extension.")
    equations = [r"\frac{I_1^3}{I_3}=\kappa=\frac{(3-\sin\varphi)^3}{(1+\sin\varphi)(1-\sin\varphi)^2}", r"\sin\varphi_m=\sin\varphi_0+(\sin\varphi-\sin\varphi_0)\frac{\varepsilon_q^p}{A+\varepsilon_q^p}"]
    notes = ["The original 1975 model hardens with plastic work. Here the same surface hardens with plastic shear strain, which is easier to follow in class.",
             "Set A = 0 for the failure criterion alone."]
    refs = ["Lade & Duncan (1975)"]
