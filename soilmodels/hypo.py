"""Hypoplastic models for sand: von Wolffersdorff (1996) and three
intergranular strain extensions (IGS, ISA and GIS).

There is no yield surface and no split into elastic and plastic strain. The
stress rate is one equation in the strain rate, nonlinear because of |d(eps)|:

    d(sigma) = L : d(eps) - N |d(eps)|        (compression positive)

Written from the published equations. The results are checked against the
curves that the numgeo authors publish with their own implementation,
https://github.com/j-machacek/numgeo-hypo-igs-isa-gis (none of its code is
used here).
"""
from __future__ import annotations

import math

import numpy as np

from .engine import C3, Model, P, surface
from .tensor import I2, SQ3, SQ23, dev, g_argyris, invariants, norm, tr

EYE = np.eye(4)


def mac(x):
    return x if x > 0 else 0.0


def unit(v):
    n = norm(v)
    return v / n if n > 1e-30 else np.zeros(4)


class Hypoplastic(Model):
    key, name = "hypo", "Hypoplasticity (basic)"
    family = "Hypoplasticity, critical state sand"
    blurb = ("One equation replaces the yield surface, flow rule and hardening law. The linear term L acts like a stiffness; the term with N and the size of the strain increment "
             "makes loading softer than unloading. The void ratio enters through two factors: f_d gives the peak and dilation of dense sand, f_e makes dense sand stiffer. "
             "Every strain increment is partly irreversible, so there is no elastic range.")
    equations = [r"\dot{\boldsymbol\sigma}=\mathsf L:\dot{\boldsymbol\varepsilon}-\mathbf N\,\|\dot{\boldsymbol\varepsilon}\|",
                 r"\mathsf L=\frac{f_bf_e}{\hat{\boldsymbol\sigma}:\hat{\boldsymbol\sigma}}\left(F^2\mathsf I+a^2\hat{\boldsymbol\sigma}\otimes\hat{\boldsymbol\sigma}\right),\quad \mathbf N=\frac{f_df_bf_e}{\hat{\boldsymbol\sigma}:\hat{\boldsymbol\sigma}}\,aF(\hat{\boldsymbol\sigma}+\hat{\boldsymbol\sigma}^*),\quad \hat{\boldsymbol\sigma}=\frac{\boldsymbol\sigma}{\mathrm{tr}\,\boldsymbol\sigma}",
                 r"\frac{e_i}{e_{i0}}=\frac{e_c}{e_{c0}}=\frac{e_d}{e_{d0}}=\exp\left[-\left(\frac{3p}{h_s}\right)^n\right]", r"f_d=\left(\frac{e-e_d}{e_c-e_d}\right)^\alpha,\qquad f_e=\left(\frac{e_c}{e}\right)^\beta"]
    notes = ["Change only e₀ and run a drained triaxial test: one set of constants gives the peak of dense sand and the contraction of loose sand.",
             "Critical state is where f_d = 1. The limit surface is where the stress stops changing at the present void ratio; it moves to the critical surface as f_d goes to 1.",
             "Known limitation (ratcheting): small stress cycles give far too much strain or pore pressure, because reloading is as soft as first loading. The intergranular strain models were made to fix this.",
             "The Lode-angle factor F uses the shape g(θ) of the numgeo version, not von Wolffersdorff's original expression. The two agree in triaxial compression. f_d also has Niemunis's correction, which keeps e above e_d on unloading.",
             "Default constants are for Karlsruhe fine sand. e₀ must lie between e_d and e_i at the starting stress."]
    refs = ["von Wolffersdorff (1996), Mech. Cohesive-frictional Mater. 1, 251–271", "Machaček, Tafili & Grandas-Tavera (2026), Int. J. Numer. Anal. Methods Geomech.; numgeo implementation and check curves: https://github.com/j-machacek/numgeo-hypo-igs-isa-gis"]
    params = [P("e0", "Initial void ratio e₀", 0.80, 0.3, 1.5, 0.01), P("phic", "Critical friction angle φ꜀ (°)", 33.06, 20, 45, 0.5), P("hs", "Granular hardness h_s (GPa)", 4.0, 0.01, 200, 0.5),
              P("n", "Compression exponent n", 0.27, 0.1, 0.8, 0.01), P("ed0", "Densest void ratio e_d0", 0.677, 0.2, 1.2, 0.01), P("ec0", "Critical void ratio e_c0", 1.054, 0.3, 1.6, 0.01),
              P("ei0", "Loosest void ratio e_i0", 1.15, 0.3, 2.0, 0.01), P("alpha", "Peak exponent α", 0.14, 0.0, 0.6, 0.01), P("beta", "Stiffness exponent β", 2.5, 0.0, 6.0, 0.1)]
    hypo = True
    deta = 0.02
    pmin = 0.05  # kPa
    tol = 2e-3  # error allowed per substep
    dmax = 5e-4  # largest strain substep

    def setup(self):
        q = self.p
        if not q["ed0"] < q["ec0"] < q["ei0"]:
            raise ValueError("the void ratios must satisfy e_d0 < e_c0 < e_i0")
        s = np.sin(np.radians(q["phic"]))
        self.hs = q["hs"] * 1e6
        self.Mc = 6 * s / (3 - s)
        self.a = SQ3 * (3 - s) / (2 * np.sqrt(2) * s)
        self.c = 3 / (3 + self.Mc)
        self.fb0 = self.hs / q["n"] * (q["ei0"] / q["ec0"]) ** q["beta"] / (3 + self.a**2 - self.a * SQ3 * ((q["ei0"] - q["ed0"]) / (q["ec0"] - q["ed0"])) ** q["alpha"])

    def init(self, sig0):
        e, q = self.p["e0"], self.p
        x = np.exp(-((tr(sig0) / self.hs) ** q["n"]))
        lo, hi = q["ed0"] * x, q["ei0"] * x
        self.advice = "" if lo <= e <= hi else f"{self.name}: at this stress the void ratio e₀ should lie between {lo:.2f} (densest) and {hi:.2f} (loosest)."
        return e, self.memory()

    def memory(self):
        """Internal variables at the start."""
        return {}

    # --- the constitutive equation --------------------------------------------
    def factors(self, sig, e):
        """(e_d, e_c, e_i, f_b, f_e, f_d) at this pressure and void ratio."""
        q = self.p
        x = max(tr(sig), 3 * self.pmin) / self.hs
        s = np.exp(-(x ** q["n"]))
        ed, ec, ei = q["ed0"] * s, q["ec0"] * s, q["ei0"] * s
        e = max(e, ed)
        fb = self.fb0 * (1 + ei) / ei * x ** (1 - q["n"])
        fe = (ec / e) ** q["beta"]
        fd = ((e - ed) / (ec - ed)) ** q["alpha"]
        if fd < 1:
            # Isotropic unloading must not take the soil below the e_d curve:
            # fdb is the f_d that would follow the curve (Niemunis).
            m = ed * q["n"] / self.hs * x ** (q["n"] - 1) * fb * fe
            fdb = (SQ3 * (1 + e) - m * SQ3 * (3 + self.a**2)) / (3 * self.a * m)
            fd = fd + (1 - fd) ** 4 * fdb
        return ed, ec, ei, fb, fe, fd

    def base(self, st):
        """L and N of the basic model, and what the extensions need."""
        sig = st.sig
        t = max(tr(sig), 3 * self.pmin)
        T = sig / t
        Td = dev(T)
        p, q, c3 = invariants(sig)
        r = norm(Td) * 3 / (SQ23 * self.Mc)
        F = 1 + r / g_argyris(c3, self.c) * (g_argyris(c3, self.c) - 1)
        *_, fb, fe, fd = self.factors(sig, st.e)
        fe, fd, raw = self.adjust(st, fe, fd)
        TT = T @ T
        LL = (F * F * EYE + self.a**2 * np.outer(T, T)) / TT
        NN = self.a * F / TT * (T + Td)
        fs = fb * fe
        return dict(L=fs * LL, N=fs * fd * NN, LL=LL, NN=NN, fs=fs, fd=fd, fe=fe, fd0=raw, F=F, eta=q / max(p, self.pmin))

    def adjust(self, st, fe, fd):
        return fe, fd, fd

    def response(self, st, B, d):
        """(A, b): d(sigma) = A d(eps) - b |d(eps)| for strain direction d."""
        return B["L"], B["N"]

    def evolve(self, st, B, de):
        """Increments of the internal variables, as a dict."""
        return {}

    def bound(self, k):
        """Keep the internal variables inside their limits."""
        return k

    def loading(self, st, d):
        return True

    # --- integration under mixed control ----------------------------------------
    def solve(self, st, S, E, dY, d):
        """Strain and stress increment for the control increment dY."""
        B = self.base(st)
        for it in range(25):
            A, b = self.response(st, B, d)
            J = S @ A + E
            try:
                xy = np.linalg.solve(J, np.column_stack([dY, S @ b]))
            except np.linalg.LinAlgError:
                xy = np.linalg.lstsq(J, np.column_stack([dY, S @ b]), rcond=None)[0]
            x, y = xy.T
            # |d(eps)| = t from t = |x + y t|, smallest positive root
            xx, m = x @ x, x @ y
            disc = max(m * m + (1 - y @ y) * xx, 0.0)
            den = np.sqrt(disc) - m
            t = xx / den if den > 1e-12 * np.sqrt(xx) else np.sqrt(xx)
            de = x + y * t
            new = unit(de)
            if norm(new - d) < 1e-7:
                break
            d = new if it < 8 else unit(new + d)
        return de, A @ de - b * norm(de), B, d

    def hypo_step(self, st, S, E, resid, drive, room, meas):
        """Advance along drive with error-controlled substeps (Heun). Stops
        early once the stress has changed enough to record a new point."""
        done, sig0 = 0.0, st.sig
        size = max(norm(drive), 1e-12)
        d = st.k.get("d", unit(drive))
        h = min(1.0, st.k.get("ds", 1e-6) / size)
        lim = self.deta * max(tr(sig0) / 3, 1.0)
        for _ in range(400):
            h = min(h, 1.0 - done)
            dY = h * (drive + resid)
            de1, ds1, B, d1 = self.solve(st, S, E, dY, d)
            n1 = norm(de1)
            if n1 > self.dmax and h * size > 1e-9:
                h *= 0.9 * self.dmax / n1
                continue
            k1 = self.evolve(st, B, de1)
            mid = self.moved(st, de1, ds1, k1)
            de2, ds2, B2, d2 = self.solve(mid, S, E, dY, d1)
            k2 = self.evolve(mid, B2, de2)
            pm = max(tr(st.sig) / 3, 1.0)
            err = max(norm(ds2 - ds1) / (2 * pm), self.memory_error(k1, k2))
            if err > self.tol and h * size > 1e-8:
                h *= max(0.2, 0.8 * np.sqrt(self.tol / err))
                continue
            de, ds = 0.5 * (de1 + de2), 0.5 * (ds1 + ds2)
            if room is not None:
                left = room - meas @ (st.sig - sig0)
                dm = meas @ ds
                if dm > left * (1 + 1e-6) + 1e-9 and h * size > 1e-10:
                    h *= min(max(left / dm, 1e-3), 0.999)
                    continue
            new = self.moved(st, de, ds, self.combine(st, B, de, k1, k2))
            load = self.loading(st, d1)
            st.sig, st.eps, st.e, st.k = new.sig, new.eps, new.e, new.k
            done += h
            d = d2
            grow = min(3.0, 0.8 * np.sqrt(self.tol / max(err, 1e-9)))
            st.k["ds"], st.k["d"] = max(h * size * max(grow, 0.3), 1e-9), d
            h = st.k["ds"] / size
            if done >= 1 - 1e-9 or norm(st.sig - sig0) > lim:
                break
            if room is not None and room - meas @ (st.sig - sig0) <= 1e-5 * max(room, 1.0):
                break
        return done, "plastic" if load else "elastic", []

    def moved(self, st, de, ds, dk):
        new = st.copy()
        new.sig, new.eps = st.sig + ds, st.eps + de
        p = tr(new.sig) / 3
        if p < self.pmin:
            new.sig = new.sig + (self.pmin - p) * I2
        new.e = (1 + st.e0) * np.exp(-tr(new.eps)) - 1
        new.k = self.bound({**new.k, **{q: st.k[q] + v for q, v in dk.items()}})
        return new

    def combine(self, st, B, de, k1, k2):
        return {q: 0.5 * (k1[q] + k2[q]) for q in k1}

    def memory_error(self, k1, k2):
        return 0.0

    # --- drawing ---------------------------------------------------------------------
    def csl(self, p):
        return self.p["ec0"] * np.exp(-((3 * np.asarray(p) / self.hs) ** self.p["n"]))

    def limit_ratio(self, fd):
        """r = q/(p Mc) for every Lode angle where the stress rate can vanish:
        f_d |L^-1 : N| = 1."""
        g = g_argyris(C3, self.c)
        lo, hi = np.zeros_like(g), np.full_like(g, 2.2) * g
        a2 = self.a**2
        for _ in range(30):
            r = 0.5 * (lo + hi)
            x = r * SQ23 * self.Mc / 3
            F = np.maximum(1 + r / g * (g - 1), 0.05)
            k = a2 * (1 / 3 + 2 * x * x) / (F * F + a2 * (1 / 3 + x * x))
            B = self.a / F * np.sqrt((1 - k) ** 2 / 3 + (2 - k) ** 2 * x * x)
            inside = fd * B < 1
            lo, hi = np.where(inside, r, lo), np.where(inside, hi, r)
        return 0.5 * (lo + hi)

    def surfaces(self, st, pmax):
        P_ = np.linspace(0, pmax, 8)
        r = self.limit_ratio(max(self.base(st)["fd"], 0.05))
        return [surface("bounding", "Limit surface at this density", P_, self.Mc * r[0] * P_, r / r[0]), surface("critical", "Critical state surface", P_, self.Mc * P_, g_argyris(C3, self.c))]

    def internals(self, st):
        ed, ec, *_ = self.factors(st.sig, st.e)
        B = self.base(st)
        return {"Relative density (ec − e)/(ec − ed)": (ec - st.e) / (ec - ed), "Density factor f_d": B["fd"], "Stiffness factor f_e": B["fe"]}


class HypoIGS(Hypoplastic):
    key, name = "igs", "Hypoplasticity + IGS"
    family = "Hypoplasticity with intergranular strain"
    blurb = ("The basic model with a memory of the last strain: the intergranular strain h, a tensor of size up to R (about 0.01%). After a full reversal the stiffness jumps to m_R times L "
             "and fades back as h turns round. This gives a small-strain stiffness and removes most of the ratcheting.")
    equations = [Hypoplastic.equations[0].replace(r"\mathsf L:", r"\mathsf M:").split("-")[0], r"\rho=\|\mathbf h\|/R,\qquad \mathsf M=\left[\rho^\chi m_T+(1-\rho^\chi)m_R\right]\mathsf L+\begin{cases}\rho^\chi(1-m_T)\mathsf L:\hat{\mathbf h}\otimes\hat{\mathbf h}-\rho^\chi\mathbf N\otimes\hat{\mathbf h}&\hat{\mathbf h}:\dot{\boldsymbol\varepsilon}>0\\ \rho^\chi(m_R-m_T)\mathsf L:\hat{\mathbf h}\otimes\hat{\mathbf h}&\hat{\mathbf h}:\dot{\boldsymbol\varepsilon}\le0\end{cases}",
                 r"\dot{\mathbf h}=\begin{cases}(\mathsf I-\hat{\mathbf h}\otimes\hat{\mathbf h}\,\rho^{\beta_R}):\dot{\boldsymbol\varepsilon}&\hat{\mathbf h}:\dot{\boldsymbol\varepsilon}>0\\ \dot{\boldsymbol\varepsilon}&\hat{\mathbf h}:\dot{\boldsymbol\varepsilon}\le0\end{cases}"] + Hypoplastic.equations[2:]
    notes = ["Open the view 'Intergranular strain ρ = |h|/R': it falls to zero after each reversal and climbs back to 1.",
             "Set m_R = m_T = 1 to come close to the basic model.",
             "Known limitation (overshooting): after a small unload–reload the stress can rise above the curve of continuous loading, because the stiffness is still raised when the old stress is reached. Compare with GIS. The numgeo version can also scale such stresses back; that option is not included here.",
             "The test starts with h fully mobilised by isotropic consolidation, as in the check curves.",
             "Plain single-element version with this app's own integration. Teaching use only."]
    refs = ["Niemunis & Herle (1997), Mech. Cohesive-frictional Mater. 2, 279–299"] + Hypoplastic.refs
    params = Hypoplastic.params + [P("mR", "Stiffness factor after 180° reversal m_R", 2.2, 1, 15, 0.1), P("mT", "Stiffness factor after 90° turn m_T", 1.1, 1, 10, 0.1), P("R", "Size of the small-strain range R (10⁻⁴)", 1.0, 0.2, 10, 0.1),
                                   P("bR", "Evolution exponent β_R", 0.1, 0.01, 2, 0.05), P("chi", "Stiffness decay exponent χ", 5.5, 0.1, 15, 0.5)]

    def setup(self):
        super().setup()
        self.R = self.p["R"] * 1e-4
        self.dmax = self.R

    def memory(self):
        return dict(h=self.R / SQ3 * I2)

    def loading(self, st, d):
        return bool(st.k["h"] @ d > 0)

    def response(self, st, B, d):
        q, h = self.p, st.k["h"]
        u = unit(h)
        x = min(norm(h) / self.R, 1.0) ** q["chi"]
        Lu = B["L"] @ u
        v = x * (1 - q["mT"]) * Lu - x * B["N"] if u @ d > 0 else x * (q["mR"] - q["mT"]) * Lu
        return (x * q["mT"] + (1 - x) * q["mR"]) * B["L"] + np.outer(v, u), np.zeros(4)

    def evolve(self, st, B, de):
        h = st.k["h"]
        u = unit(h)
        return dict(h=de - u * mac(u @ de) * min(norm(h) / self.R, 1.0) ** self.p["bR"])

    def bound(self, k):
        n = norm(k["h"])
        return {**k, "h": k["h"] * self.R / n} if n > self.R else k

    def memory_error(self, k1, k2):
        return 0.1 * norm(k2["h"] - k1["h"]) / (2 * self.R)

    def internals(self, st):
        return {"Intergranular strain ρ = |h|/R": min(norm(st.k["h"]) / self.R, 1.0), **super().internals(st)}


class HypoGIS(HypoIGS):
    key, name = "gis", "Hypoplasticity + GIS"
    blurb = ("A generalised form of the intergranular strain concept. One factor k (from 1 to m_R) scales the stiffness, and the same k reduces the irreversible part according to the distance S from the asymptotic state boundary surface. "
             "On that surface (S = 1) nothing is reduced, so overshooting is much smaller. A second variable Ω remembers cyclic preloading.")
    equations = [r"\dot{\boldsymbol\sigma}=k\,f_bf_e\,\mathcal L:\left(\dot{\boldsymbol\varepsilon}-\mathbf m\,f_d^A\|\mathbf B\|\,S^{\,k^\gamma}\|\dot{\boldsymbol\varepsilon}\|\right),\quad\mathbf B=\mathcal L^{-1}:\mathcal N,\ \mathbf m=\mathbf B/\|\mathbf B\|",
                 r"S=f_d/f_d^A,\qquad k=\rho^{\chi_R}m_T+(1-\rho^{\chi_R})m_R+\rho^{\chi_R}\begin{cases}(1-m_T)\,\hat{\mathbf h}:\mathbf d&\hat{\mathbf h}:\mathbf d>0\\-(m_R-m_T)\,\hat{\mathbf h}:\mathbf d&\hat{\mathbf h}:\mathbf d\le0\end{cases}",
                 r"\gamma=\gamma_\chi\left[\chi_0+\Omega(\chi_{max}-\chi_0)\right],\qquad\dot\Omega=C_\Omega(1-\rho^{\gamma_\Omega}-\Omega)\|\dot{\boldsymbol\varepsilon}\|", HypoIGS.equations[2]] + Hypoplastic.equations[2:]
    notes = ["Compare with IGS in the overshooting demonstration.", "Open the view 'Distance S to the state boundary surface'. S = 1 is on the surface; the smaller S is, the more reversible the response.",
             "Ω grows during small cycles, so later cycles give less strain and pore pressure than the first ones."] + HypoIGS.notes[3:]
    refs = ["Mugele, Stutz & Mašín (2024), Computers and Geotechnics 173, 106480"] + Hypoplastic.refs
    params = HypoIGS.params[:-1] + [P("chi", "Stiffness decay exponent χ_R", 5.5, 0.1, 15, 0.5), P("chi0", "Accumulation exponent χ₀", 1.27, 0.1, 10, 0.1), P("chimax", "Exponent after many cycles χ_max", 1.92, 0.1, 20, 0.1),
                                    P("gchi", "Exponent factor γ_χ", 2.0, 0.1, 10, 0.1), P("gom", "Preloading exponent γ_Ω", 1.0, 0.1, 10, 0.1), P("Com", "Preloading rate C_Ω", 48.0, 0, 1000, 5)]

    def memory(self):
        return {**super().memory(), "om": 0.0}

    def boundary(self, st, B):
        """f_d on the asymptotic state boundary surface. On it the stress
        ratio and e/e_c stay constant, which fixes the strain direction as
        B + x C; |d| = 1 then gives f_d."""
        t = max(tr(st.sig), 3 * self.pmin)
        T = st.sig / t
        Bv = np.linalg.solve(B["LL"], B["NN"])
        s = unit(T)
        C = np.linalg.solve(B["LL"], s) / B["fs"]
        G = tr(s) * self.p["n"] / self.hs * (t / self.hs) ** (self.p["n"] - 1)
        w = (1 + st.e) / st.e
        x = w * tr(Bv) / (G - w * tr(C))
        return Bv, 1 / max(norm(Bv + x * C), 1e-9)

    def response(self, st, B, d):
        q, h = self.p, st.k["h"]
        if "bv" not in B:
            B["bv"], fdA = self.boundary(st, B)
            B["fdA"], B["S"] = fdA, max(B["fd"] / fdA, 1e-6)
        x = min(norm(h) / self.R, 1.0) ** q["chi"]
        c = unit(h) @ d
        k = max(x * q["mT"] + (1 - x) * q["mR"] + (x * (1 - q["mT"]) * c if c > 0 else -x * (q["mR"] - q["mT"]) * c), 1.0)
        gam = q["gchi"] * (q["chi0"] + st.k["om"] * (q["chimax"] - q["chi0"]))
        return k * B["L"], k * B["fs"] * B["fdA"] * B["S"] ** (k**gam) * B["NN"]

    def loading(self, st, d):
        return True  # never fully reversible

    def evolve(self, st, B, de):
        q, om = self.p, st.k["om"]
        rho = min(norm(st.k["h"]) / self.R, 1.0)
        return {**super().evolve(st, B, de), "om": q["Com"] * (1 - rho ** q["gom"] - om) * norm(de)}

    def internals(self, st):
        B = self.base(st)
        return {**super().internals(st), "Distance S to the state boundary surface": B["fd"] / self.boundary(st, B)[1], "Cyclic preloading Ω": st.k["om"]}


class HypoISA(HypoIGS):
    key, name = "isa", "Hypoplasticity + ISA"
    blurb = ("The intergranular strain gets its own small yield surface (a ball of radius R/2 around c, inside a larger ball of radius R). Inside it the response is truly elastic with stiffness m_R L. "
             "Two more variables follow the number of small cycles (ε_acc) and the fabric change after dilation (f_z), so the model can reach cyclic mobility.")
    equations = [r"F_H=\|\mathbf h-\mathbf c\|-R/2\le0,\qquad\dot{\mathbf h}=\dot{\boldsymbol\varepsilon}-\dot\lambda\mathbf N_h,\qquad\dot{\mathbf c}=\dot\lambda\,\beta_h\left(\tfrac R2\mathbf d-\mathbf c\right)/R",
                 r"\dot{\boldsymbol\sigma}=\begin{cases}m_R\mathsf L:\dot{\boldsymbol\varepsilon}&F_H<0\\\left[m_R+(1-m_R)y_h\right]\left(\mathsf L-\rho^\chi\mathbf N\otimes\mathbf N_h\right):\dot{\boldsymbol\varepsilon}&\text{otherwise}\end{cases},\quad y_h=\rho^\chi\langle\mathbf N_h:\mathbf d\rangle",
                 r"\rho=1-\frac{\|R\mathbf N_h-\mathbf h\|}{2R},\quad\chi=\chi_0+\varepsilon_{acc}(\chi_{max}-\chi_0),\quad\dot\varepsilon_{acc}=\frac{C_a}{R}(1-y_h-\varepsilon_{acc})\|\dot{\boldsymbol\varepsilon}\|",
                 r"\dot{\mathbf z}=c_z\left\langle\frac{q/p}{f_dM_cF}-1\right\rangle(\mathbf N_h-\mathbf z)\|\dot{\boldsymbol\varepsilon}\|,\qquad f_z=\langle-\mathbf z:\mathbf N_h\rangle"] + Hypoplastic.equations[2:]
    notes = ["Run undrained cyclic simple shear and open the view 'Fabric factor f_z': it switches on after dilation and speeds up the loss of p′ on reversal.",
             "C_a sets how fast small cycles change the exponent χ. Set C_a = 0 to switch that off.",
             "Default constants are the Karlsruhe fine sand set of Tafili et al. (2024) quoted by the numgeo authors. With a large β_h,max the result is sensitive to the starting state, so read cycle counts as approximate.",
             HypoIGS.notes[2]] + HypoIGS.notes[3:]
    refs = ["Fuentes, Wichtmann, Gil & Lascarro (2020), Acta Geotechnica 15, 1513–1531"] + Hypoplastic.refs
    params = [P(**{**p.__dict__, "default": 1.212}) if p.key == "ei0" else p for p in Hypoplastic.params] + [
        P("mR", "Small-strain stiffness factor m_R", 5.0, 1, 15, 0.1), P("R", "Size of the small-strain range R (10⁻⁴)", 1.4, 0.2, 10, 0.1), P("b0", "Hardening β_h0", 0.2, 0.01, 5, 0.05), P("bmax", "Hardening limit β_h,max", 15.0, 0.01, 20, 0.5),
        P("chi0", "Decay exponent χ₀", 5.0, 0.1, 15, 0.5), P("chimax", "Decay exponent after many cycles χ_max", 16.7, 0.1, 30, 0.5), P("Ca", "Accumulation rate C_a", 0.018, 0, 0.5, 0.005), P("cz", "Fabric rate c_z", 1000.0, 0, 5000, 50)]

    def memory(self):
        h = self.R / SQ3 * I2
        return dict(h=h, c=h / 2, acc=0.0, z=np.zeros(4), fz=0.0)

    def adjust(self, st, fe, fd):
        fz = st.k["fz"]
        return fe - mac(fe - 1) * fz, fd + mac(1 - fd) * fz, fd

    def normal(self, st):
        """(N_h, rho^chi) at the present intergranular strain."""
        k, q = st.k, self.p
        N = unit(k["h"] - k["c"])
        rho = min(max(1 - norm(self.R * N - k["h"]) / (2 * self.R), 0.0), 1.0)
        return N, rho ** (q["chi0"] + k["acc"] * (q["chimax"] - q["chi0"]))

    def loading(self, st, d):
        x = st.k["h"] - st.k["c"]
        return bool(norm(x) >= self.R / 2 * (1 - 1e-6) and x @ d > 0)

    def response(self, st, B, d):
        mR = self.p["mR"]
        if not self.loading(st, d):
            return mR * B["L"], np.zeros(4)
        N, x = self.normal(st)
        return (mR + (1 - mR) * x * (N @ d)) * (B["L"] - x * np.outer(B["N"], N)), np.zeros(4)

    def evolve(self, st, B, de):
        """h and c by a backward Euler step on the ball |h - c| = R/2; the
        other variables from their rates."""
        q, k, R = self.p, st.k, self.R
        n, d = norm(de), unit(de)
        h0, c0 = k["h"], k["c"]
        on = self.loading(st, d)
        N, x = self.normal(st)
        yh = x * (N @ d) if on else 0.0
        out = dict(acc=q["Ca"] / R * (1 - yh - k["acc"]) * n, z=(1 - np.exp(-q["cz"] * mac(B["eta"] / max(B["fd0"] * self.Mc * B["F"], 1e-6) - 1) * n)) * (N - k["z"]))
        ht, r = h0 + de, R / 2
        if norm(ht - c0) <= r:
            return {**out, "h": de, "c": np.zeros(4)}
        # c = c0 + t (r d - c0) with t = a/(1 + a), a = beta lambda / R, so the
        # condition |ht - lambda N - c| = r needs only these scalar products
        u, g = ht - c0, r * d - c0
        uu, ug, gg, cc, cg, uc = (float(v) for v in (u @ u, u @ g, g @ g, c0 @ c0, c0 @ g, u @ c0))
        b0, bm, free = q["b0"], q["bmax"], 1 - k["fz"]

        def gap(a):
            t = a / (1 + a)
            vv = math.sqrt(max(uu - 2 * t * ug + t * t * gg, 1e-40))
            c2 = cc + 2 * t * cg + t * t * gg
            Nc = (uc + t * (ug - cg) - t * t * gg) / vv
            prod = (r * r + c2) ** 2 - 4 * r * r * Nc * Nc  # |R N - h|^2 |h|^2
            fh = min(abs(r * r - c2) / math.sqrt(prod), 1.0) if prod > 1e-20 * r**4 else 1.0
            return vv - r - a * R / (bm + (b0 - bm) * free * fh)

        lo, hi = 0.0, 0.02 * (math.sqrt(uu) - r) / R * min(b0, bm)
        while gap(hi) > 0 and hi < 1e9:  # the smallest root continues the old state
            lo, hi = hi, hi * 1.25
        for _ in range(50):
            a = 0.5 * (lo + hi)
            if gap(a) > 0:
                lo = a
            else:
                hi = a
            if hi - lo < 1e-9 * hi:
                break
        c = c0 + hi / (1 + hi) * g
        h = c + r * unit(ht - c)
        return {**out, "h": h - h0, "c": c - c0}

    def combine(self, st, B, de, k1, k2):
        k = self.evolve(st, B, de)  # an average would leave the ball |h - c| = R/2
        return {**super().combine(st, B, de, k1, k2), "h": k["h"], "c": k["c"]}

    def bound(self, k):
        x = k["h"] - k["c"]
        z = k["z"] / max(norm(k["z"]), 1.0)
        return {**k, "z": z, "fz": min(mac(-(z @ unit(x))), 1.0)}

    def internals(self, st):
        N, _ = self.normal(st)
        rho = 1 - norm(self.R * N - st.k["h"]) / (2 * self.R)
        d = Hypoplastic.internals(self, st)
        return {"Intergranular strain factor ρ": rho, **d, "Small-cycle memory ε_acc": st.k["acc"], "Fabric factor f_z": st.k["fz"]}


__all__ = ["Hypoplastic", "HypoIGS", "HypoGIS", "HypoISA"]
