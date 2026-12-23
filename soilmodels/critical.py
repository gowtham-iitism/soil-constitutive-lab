"""Critical state models with an isotropically hardening surface:
Modified Cam Clay and NorSand."""
from __future__ import annotations

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, dev, g_argyris, invariants, num_gradient, tr


class ModifiedCamClay(Model):
    key, name = "mcc", "Modified Cam Clay"
    family = "Critical state, isotropic hardening"
    blurb = ("One elliptical yield surface whose size is the preconsolidation pressure p꜀. Plastic compression expands it (wet side) and plastic "
             "dilation shrinks it (dry side), until the stress point reaches the critical state line and shearing continues at constant volume.")
    equations = [r"f=\frac{q^2}{M^2}-p'(p_c-p')=0,\quad g=f", r"\frac{dp_c}{p_c}=\frac{1+e}{\lambda-\kappa}\,d\varepsilon_v^p", r"K=\frac{(1+e)p'}{\kappa}"]
    notes = ["Run drained triaxial at OCR = 1 and at OCR = 8: hardening and contraction against softening and dilation, with the same final q/p′.",
             "In e–log p′, follow the state onto the critical state line.",
             "Inside the ellipse the response is purely elastic, so undrained cycles stop generating pore pressure."]
    refs = ["Roscoe & Burland (1968)"]
    params = [P("M", "Critical state ratio M", 1.0, 0.3, 1.8, 0.05), P("lam", "Compression index λ", 0.20, 0.02, 0.6, 0.01), P("kap", "Swelling index κ", 0.04, 0.002, 0.2, 0.005),
              P("nu", "Poisson's ratio ν", 0.3, 0.0, 0.45, 0.01), P("N", "Void ratio on NCL at p′ = 1 kPa", 2.0, 0.6, 5.0, 0.05), P("OCR", "Overconsolidation ratio p꜀/p꜀,min", 1.0, 1.0, 50.0, 0.5),
              P("shape", "π-plane shape", "Circle", choices=("Circle", "Lode-dependent (equal φ)"))]

    def setup(self):
        M = self.p["M"]
        self.cc = 1.0 if self.p["shape"] == "Circle" else 3 / (3 + M)

    def g(self, c3):
        return 1.0 if self.cc == 1.0 else g_argyris(c3, self.cc)

    def init(self, sig0):
        p, q, c3 = invariants(sig0)
        pc = self.p["OCR"] * (p + q * q / (self.p["M"] * self.g(c3)) ** 2 / p) * (1 + 1e-6)
        return self.p["N"] - self.p["lam"] * np.log(pc) + self.p["kap"] * np.log(pc / p), dict(pc=pc)

    def moduli(self, st):
        K = (1 + st.e) * max(tr(st.sig) / 3, 0.5) / self.p["kap"]
        nu = self.p["nu"]
        return K, 1.5 * K * (1 - 2 * nu) / (1 + nu)

    def f(self, sig, pc):
        p, q, c3 = invariants(sig)
        return (q * q / (self.p["M"] * self.g(c3)) ** 2 - p * (pc - p)) / pc

    def yields(self, sig, st):
        return np.array([self.f(sig, st.k["pc"])])

    def mech(self, i, st):
        pc = st.k["pc"]
        n = num_gradient(lambda s: self.f(s, pc), st.sig)
        p = tr(st.sig) / 3
        rate = pc * (1 + st.e) / (self.p["lam"] - self.p["kap"]) * tr(n)

        def apply(lam):
            st.k = {**st.k, "pc": max(st.k["pc"] + lam * rate, 0.5)}

        return n, n, p / pc * rate, apply

    def csl(self, p):
        return self.p["N"] - (self.p["lam"] - self.p["kap"]) * np.log(2) - self.p["lam"] * np.log(p)

    def ncl(self, p):
        return self.p["N"] - self.p["lam"] * np.log(p)

    def surfaces(self, st, pmax):
        pc, M = st.k["pc"], self.p["M"]
        g = np.broadcast_to(self.g(C3), C3.shape)
        P_ = pc * 0.5 * (1 - np.cos(np.linspace(0, np.pi, 25)))
        PM = np.linspace(0, pmax, 8)
        return [surface("yield", "Yield surface", P_, M * np.sqrt(np.maximum(P_ * (pc - P_), 0)), g), surface("critical", "Critical state surface", PM, M * PM, g)]

    def internals(self, st):
        return {"Preconsolidation pressure p꜀ (kPa)": st.k["pc"], "Current OCR p꜀/p′": st.k["pc"] / max(tr(st.sig) / 3, 0.1)}


class NorSand(Model):
    key, name = "norsand", "NorSand"
    family = "Critical state, state-parameter based"
    blurb = ("A critical state model for sand in which the yield surface size is NOT tied to void ratio. The state parameter ψ = e − e꜀ limits how far "
             "the surface can harden, which gives peak strength and dilation in dense sand and collapse in loose sand.")
    equations = [r"\frac{\eta}{M_i}=1+\ln\frac{p_i}{p'}", r"D^p=M_i-\eta,\quad M_i=M_\theta\left(1-\frac{N\chi_i|\psi_i|}{M_{tc}}\right)",
                 r"\frac{dp_i}{p_i}=H\frac{M_i}{M_{i,tc}}\left(\frac{p'}{p_i}\right)^2\left[\exp\left(\frac{-\chi_i\psi_i}{M_{i,tc}}\right)-\frac{p_i}{p'}\right]d\varepsilon_q^p"]
    notes = ["Compare ψ₀ = −0.1 and ψ₀ = +0.05 in undrained triaxial: dilative hardening against static liquefaction.",
             "The image pressure pᵢ (where D = 0) hardens towards its limit; softening begins when the limit moves below pᵢ.",
             "Teaching version: monotonic loading, elastic unloading, no softening from principal stress rotation."]
    refs = ["Jefferies (1993)", "Jefferies & Shuttle (2005)", "Jefferies & Been (2016), Soil Liquefaction"]
    params = [P("Gam", "Critical void ratio Γ at 1 kPa", 0.90, 0.5, 1.6, 0.01), P("lam", "CSL slope λₑ (ln)", 0.022, 0.002, 0.15, 0.002), P("M", "Critical ratio Mₜ꜀", 1.25, 0.8, 1.7, 0.01),
              P("N", "Volumetric coupling N", 0.3, 0.0, 0.6, 0.05), P("chi", "State–dilatancy χₜ꜀", 3.5, 1.0, 8.0, 0.1), P("psi0", "Initial state parameter ψ₀", -0.08, -0.35, 0.15, 0.01),
              P("H0", "Hardening H₀", 100.0, 10, 1000, 10), P("Hpsi", "Hardening H_ψ", 200.0, 0, 5000, 50),
              P("G100", "Shear modulus at 100 kPa (kPa)", 50000.0, 2000, 3e5, 5000), P("nG", "Modulus exponent", 0.5, 0.0, 1.0, 0.05), P("nu", "Poisson's ratio ν", 0.2, 0.0, 0.45, 0.01), P("OCR", "Overconsolidation ratio R", 1.0, 1.0, 20.0, 0.5)]

    def Mth(self, c3):
        M = self.p["M"]
        th = np.arccos(np.clip(c3, -1, 1)) / 3
        return M - M * M / (3 + M) * np.cos(1.5 * (np.pi / 6 - th) + np.pi / 4)

    def csl(self, p):
        return self.p["Gam"] - self.p["lam"] * np.log(p)

    def _image(self, pi, e):
        M, chi = self.p["M"], self.p["chi"]
        psi = e - self.csl(pi)
        chii = chi / (1 - self.p["lam"] * chi / M)
        fac = max(1 - self.p["N"] * chii * abs(psi) / M, 0.3)
        return psi, chii, fac

    def init(self, sig0):
        p, q, c3 = invariants(sig0)
        e = self.csl(p) + self.p["psi0"]
        pi = p * self.p["OCR"] / np.e
        for _ in range(60):
            Mi = self.Mth(c3) * self._image(pi, e)[2]
            pi = self.p["OCR"] * p * np.exp(q / p / Mi - 1) * (1 + 1e-6)
        return e, dict(pi=pi)

    def moduli(self, st):
        G = self.p["G100"] * (max(tr(st.sig) / 3, 0.5) / 100) ** self.p["nG"]
        nu = self.p["nu"]
        return 2 * G * (1 + nu) / (3 * (1 - 2 * nu)), G

    def f(self, sig, pi, fac):
        p, q, c3 = invariants(sig)
        p = np.maximum(p, 1e-3)
        return q - p * self.Mth(c3) * fac * (1 + np.log(pi / p))

    def yields(self, sig, st):
        return np.array([self.f(sig, st.k["pi"], self._image(st.k["pi"], st.e)[2])])

    def mech(self, i, st):
        pi = st.k["pi"]
        psi_i, chii, fac = self._image(pi, st.e)
        p, q, c3 = invariants(st.sig)
        n = num_gradient(lambda s: self.f(s, pi, fac), st.sig)
        Mi = self.Mth(c3) * fac
        Mitc = self.p["M"] * fac
        r = 1.5 * dev(st.sig) / max(q, 1e-6) + I2 * (Mi - q / p) / 3
        H = max(self.p["H0"] - self.p["Hpsi"] * (st.e - self.csl(p)), 10.0)
        rate = pi * H * Mi / Mitc * (p / pi) ** 2 * (np.exp(-chii * psi_i / Mitc) - pi / p)
        h = 1e-4 * pi
        dfdpi = (self.f(st.sig, pi + h, self._image(pi + h, st.e)[2]) - self.f(st.sig, pi - h, self._image(pi - h, st.e)[2])) / (2 * h)

        def apply(lam):
            st.k = {**st.k, "pi": max(st.k["pi"] + lam * rate, 0.05)}

        return n, r, -dfdpi * rate, apply

    def surfaces(self, st, pmax):
        pi = st.k["pi"]
        psi_i, chii, fac = self._image(pi, st.e)
        M = self.p["M"]
        g = self.Mth(C3) / M
        cap = pi / np.exp(-chii * psi_i / (M * fac))  # smallest p' allowed by the hardening limit
        P_ = pi * np.e * np.sort(np.concatenate([[1e-3, 0.004, 0.015], 0.5 * (1 - np.cos(np.linspace(0.35, np.pi, 24)))]))
        Q = P_ * M * fac * (1 + np.log(pi / P_))
        PM = np.linspace(0, pmax, 8)
        return [surface("yield", "Yield surface", P_, np.maximum(Q, 0), g), surface("critical", "Critical state surface", PM, M * PM, g),
                surface("bounding", "Hardening limit (peak strength)", PM, PM * M * fac * (1 + np.log(pi / cap)), g)]

    def internals(self, st):
        psi_i, chii, fac = self._image(st.k["pi"], st.e)
        p = tr(st.sig) / 3
        return {"Image pressure pᵢ (kPa)": st.k["pi"], "Hardening limit pᵢ,max (kPa)": p * np.exp(-chii * psi_i / (self.p["M"] * fac)), "State parameter ψ": st.e - self.csl(max(p, 0.05))}
