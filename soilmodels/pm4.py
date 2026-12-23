"""PM4Sand (version 3.1 form) and PM4Silt (version 1), plane strain.

Equations follow Table 2.1 of the two UC Davis manuals (UCD/CGM-15/01 and
UCD/CGM-18/01). Where the manuals give no value or formula, and for the
version 3.1 changes to PM4Sand (exponent 2 in h_p, C_D = 0.16, C_eps, the
low-pressure limits), the open-source OpenSees implementations by L. Chen and
P. Arduino were used as the reference; no code was copied. p and s are IN-PLANE quantities: p = (sxx + syy)/2.
The out-of-plane stress is not part of these models; it is carried as the
in-plane mean so that the state can be drawn in principal stress space.
"""
from __future__ import annotations

import numpy as np

from .engine import Model, P, surface
from .sanisand import mac
from .tensor import PA, SQ2, norm

IP = np.array([1.0, 1.0, 0.0, 0.0])
VOL2 = np.outer(np.array([1.0, 1.0, 1.0, 0.0]), IP)  # zz row carries dp
DEV2 = np.array([[0.5, -0.5, 0, 0], [-0.5, 0.5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1.0]])
# out-of-plane strain is always zero; the small term only keeps the matrix regular
ZZ = np.diag([0, 0, 1e-9, 0])


def s2(sig):
    d = 0.5 * (sig[1] - sig[0])
    return np.array([-d, d, 0.0, sig[3]])


class _PM4(Model):
    family = "Bounding surface, plane strain, earthquake loading"
    plane_strain_only = True
    tol_rel = 1e-6
    cone = True
    deta = 0.01
    pref_step = 2.0
    CD = 0.1
    floor = PA / 200

    def init(self, sig0):
        p = 0.5 * (sig0[0] + sig0[1])
        sig0[2] = p
        r = s2(sig0) / p
        z = np.zeros(4)
        self.prepare(p, sig0[1])
        self.floor = max(p / 200, PA / 200)
        # ain: true reversal point, app: apparent one, ainp: the previous apparent one
        k = dict(a=r, ain=r, app=r, ainp=r, z=z, zin=z, zcum=0.0, zpk=self.zmax / 1e5, pzp=p / 100, zxp=self.zmax * p / 50, amin=r, amax=r)
        return self.e0, k

    @property
    def width(self):
        return self.p["m"] / SQ2

    pmean = staticmethod(lambda sig: 0.5 * (sig[0] + sig[1]))
    sdev = staticmethod(s2)

    def pp(self, sig):
        return max(0.5 * (sig[0] + sig[1]), self.floor)

    def moduli(self, st):
        q, k = self.p, st.k
        p = self.pp(st.sig)
        Mb = self.ratios(p, st.e)[1]
        Mcur = SQ2 * norm(s2(st.sig)) / p
        zr = k["zcum"] / self.zmax
        G = self.G0 * PA * (p / PA) ** self.nG * (1 - 0.5 * min(Mcur / Mb, 1.0) ** 4) * (1 + zr) / (1 + zr * q["CGD"])
        return 2 * (1 + q["nu"]) / (3 * (1 - 2 * q["nu"])) * G, G

    def De(self, st):
        K, G = self.moduli(st)
        return K * VOL2 + 2 * G * DEV2 + K * ZZ

    def yields(self, sig, st):
        p = 0.5 * (sig[0] + sig[1])
        return np.array([norm(s2(sig) - p * st.k["a"]) - self.p["m"] * p / SQ2])

    def mech(self, i, st, n):
        q, k = self.p, st.k
        p = self.pp(st.sig)
        r = s2(st.sig) / p
        if (k["a"] - k["ain"]) @ n < 0:  # the loading direction has reversed
            a, app = k["a"], k["app"]
            lo = np.where(app > 0, np.minimum(k["amin"], a), k["amin"])
            hi = np.where(app > 0, k["amax"], np.maximum(k["amax"], a))
            # reversal without a change of sign: the apparent start is the
            # smallest value reached so far, never past zero (Fig. 2.5)
            new = np.where(n > 0, np.maximum(lo, 0), np.minimum(hi, 0)) if a[3] * app[3] > 0 else a
            k = {**k, "ainp": app, "ain": a, "app": new, "zin": k["z"], "amin": lo, "amax": hi}
        a, m, z = k["a"], q["m"], k["z"]
        xi, Mb, Md = self.ratios(p, st.e)
        zmax, zcum, zpk = self.zmax, k["zcum"], k["zpk"]
        ab, ad, an = (Mb - m) / SQ2, (Md - m) / SQ2, a @ n
        K, G = self.moduli(st)
        xtrue, xin = mac((a - k["ain"]) @ n), mac((a - k["app"]) @ n)
        # inside the previous loop the plastic modulus starts from the true reversal
        crev = (xin + self.ho / 200) / (xtrue + self.ho / 200) if (a - k["ainp"]) @ n <= 0 else 1.0
        zn = z @ n
        # plastic modulus
        ho = self.ho
        xb = ab - an
        Cz1, Cz2 = zpk / (zcum + zmax / 5), zpk / (zcum + zmax / 100)
        Cp2 = mac(k["pzp"] - p) / (mac(k["pzp"] - p) + self.pmin)
        Cka = 1 + self.Ckaf / (1 + (2.5 * xtrue) ** 2) * Cp2 * Cz1
        den = (np.exp(xin) - 1 + ho / 200) * (1 + 2.0 * zpk / zmax * mac(xb) * np.sqrt(max(1 - Cz2, 0)))
        Kp = G * ho * np.sign(xb) * np.sqrt(max(abs(xb), 1e-8)) / den * Cka * crev
        # dilatancy
        Czin1 = 1 - np.exp(-2 * abs(k["zin"] @ n - zn) / zmax)
        Crot1 = 1 + 2 * mac(-zn) / (SQ2 * zmax) * (1 - Czin1)
        adR = (Md / Crot1 - m) / SQ2
        Cpmin = self.cpmin(p)
        if adR - an < 0:
            Cpzp = 1 / (1 + (2.5 * p / k["pzp"]) ** 5) if k["pzp"] > 0 else 0.0
            w = (zcum - zpk) / (3 * zmax)
            Czin2 = (1 + Czin1 * w) / (1 + 3 * Czin1 * w)
            fz = max(1 - mac(-zn) / (SQ2 * zpk), 0.0) ** 3 if zpk > 0 else 1.0
            Ad = self.Ado * Czin2 / (zcum**2 / zmax * fz * self.Ce**2 * Cpzp * (Cpmin if self.key == "pm4sand" else 1.0) * Czin1 + 1)
            Dn = -Ad * mac(an - ad)
            Dr = Ad * mac(-zn) / (SQ2 * zmax) * (adR - an) / self.CDR
            Mcur = SQ2 * norm(r)
            D = Dn if Dn < Dr else Dn + (Dr - Dn) * mac(Mb - Mcur) / (mac(Mb - Mcur) + 0.01)
        else:
            Crot2 = 1 - Cz2
            Cdz = max((1 - Crot2 * SQ2 * zpk / zmax) * zmax / (zmax + Crot2 * zcum), self.cdz_min())
            Cin = 2 * mac(zn) / (SQ2 * zmax)
            Adc = self.Ado * (1 + mac(zn)) / (self.hp(xi) * Cdz)
            Kp = max(Kp, 0.0)
            D = self.contraction(Adc, (xin + Cin) ** 2, mac(ad - an), xb, xi, p)
        D = self.low_p(D, p, Mb, Md)
        nf = n - IP * (an + m / SQ2) / 2
        rr = n + IP * D / 2
        xs = xb if abs(xb) > 1e-4 else 1e-4
        da = Kp / (p * xs) * (ab * n - a)

        def apply(lam):
            s = k
            new = {**s, "a": s["a"] + lam * da}
            if ad - an < 0 and D < 0 and lam > 0:
                cz = q["cz"] / (1 + mac(s["zcum"] / (2 * zmax) - 1))
                znew = s["z"] + (1 - np.exp(-cz * lam)) * (-zmax * n - s["z"])
                size = norm(znew) / SQ2
                new.update(z=znew, zcum=s["zcum"] + norm(znew - s["z"]) / SQ2, zpk=max(s["zpk"], size))
                if size * p > s["zxp"]:
                    new.update(zxp=size * p, pzp=p)
            st.k = new

        return nf, rr, p * (da @ n), apply, n, da

    def low_p(self, D, p, Mb, Md):
        if D < 0 and p < 2 * self.floor:
            return min(D, -3.5 * self.Ado * mac(Mb - Md) * (2 * self.floor - p) / self.floor)
        return D

    def cdz_min(self):
        return 1 / (1 + self.zmax / 2)

    def cpmin(self, p):
        return 1 / (1 + (self.pmin / p) ** 2)

    def correct(self, st, active):
        p = 0.5 * (st.sig[0] + st.sig[1])
        s = s2(st.sig)
        if p < self.floor:
            p = self.floor
        st.sig = s + p * np.array([1.0, 1.0, 1.0, 0.0])
        v = s / p - st.k["a"]
        d, rad = norm(v), self.p["m"] / SQ2
        if d > rad:
            st.sig = p * (np.array([1.0, 1.0, 1.0, 0.0]) + st.k["a"] + v / d * rad)

    def surfaces(self, st, pmax):
        xi, Mb, Md = self.ratios(self.pp(st.sig), st.e)
        P_ = np.linspace(0, pmax, 8)
        c = np.sqrt(3) / 2  # M is defined on (s1 - s3)/p, the plots use q = sqrt(3 J2)
        return [surface("yield", "Yield cone", P_, c * self.p["m"] * P_, None, st.k["a"]), surface("bounding", "Bounding surface", P_, c * Mb * P_), surface("dilatancy", "Dilatancy surface", P_, c * Md * P_), surface("critical", "Critical state surface", P_, c * self.M * P_)]

    def internals(self, st):
        xi, Mb, Md = self.ratios(self.pp(st.sig), st.e)
        return {self.state_label: xi, "Bounding ratio Mᵇ": Mb, "Dilatancy ratio Mᵈ": Md, "Fabric magnitude |z|/√2": norm(st.k["z"]) / SQ2, "Cumulative fabric z_cum": st.k["zcum"]}


class PM4Sand(_PM4):
    key, name = "pm4sand", "PM4Sand"
    state_label = "Relative state parameter ξ_R"
    blurb = ("SANISAND rebuilt for earthquake engineering practice. Three main inputs (relative density, shear modulus, contraction rate) are enough; everything else has "
             "defaults tuned to liquefaction correlations. Fabric history terms let shear strain keep accumulating after liquefaction.")
    equations = [r"\xi_R=\frac{R}{Q-\ln(100p/p_A)}-D_R,\quad M^b=Me^{-n^b\xi_R},\quad M^d=Me^{n^d\xi_R}", r"K_p=Gh_o\frac{[(\boldsymbol\alpha^b-\boldsymbol\alpha):\mathbf n]^{0.5}}{\exp[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n]-1+C_{\gamma1}}\cdot\frac{C_{K\alpha}}{1+C_{Kp}\frac{z_{peak}}{z_{max}}\langle\cdot\rangle\sqrt{1-C_{zpk2}}}",
                 r"D=A_{dc}\left[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n+C_{in}\right]^2\frac{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n}{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n+C_D}\ (\text{contraction})", r"d\mathbf z=-\frac{c_z}{1+\langle z_{cum}/2z_{max}-1\rangle}\frac{\langle-d\varepsilon_v^p\rangle}{D}(z_{max}\mathbf n+\mathbf z)"]
    notes = ["The manual pairs D_R = 35, 55, 75 % with G₀ = 476, 677, 890 and h_po = 0.53, 0.40, 0.63, targeting CRR of 0.090, 0.147 and 0.312 (3% strain in 15 cycles). This version takes about 15, 15 and 13 to 14 cycles at K₀ = 0.5.",
             "Plane strain only, so triaxial tests are not offered.",
             "Teaching implementation of the published equations, not the authors' DLL: post-shaking reconsolidation is left out. It uses the version 3.1 changes (h_p exponent, C_D, C_ε, low-pressure limits) and the C_DR rule as found in the open-source OpenSees model, because the version 3 manual gives no formula for C_DR. Do not use it for design."]
    refs = ["Boulanger & Ziotopoulou (2015), PM4Sand version 3, UCD/CGM-15/01", "OpenSees PM4Sand material (Chen & Arduino), used as the reference for version 3.1"]
    params = [P("Dr", "Relative density D_R", 0.55, 0.15, 0.95, 0.05), P("Go", "Shear modulus G₀ (0 = from D_R)", 0.0, 0, 2000, 10), P("hpo", "Contraction rate h_po", 0.40, 0.01, 20.0, 0.05),
              P("ho", "h₀ (0 = default)", 0.0, 0, 3, 0.05, group="Advanced"), P("emax", "e_max", 0.8, 0.5, 1.5, 0.01, group="Advanced"), P("emin", "e_min", 0.5, 0.2, 0.9, 0.01, group="Advanced"),
              P("nb", "nᵇ", 0.5, 0, 2, 0.05, group="Advanced"), P("nd", "nᵈ", 0.1, 0, 2, 0.05, group="Advanced"), P("phi", "φ′cv (°)", 33.0, 20, 42, 0.5, group="Advanced"), P("nu", "Poisson's ratio ν", 0.3, 0, 0.45, 0.01, group="Advanced"),
              P("Q", "Bolton Q", 10.0, 5, 12, 0.5, group="Advanced"), P("R", "Bolton R", 1.5, 0.5, 3, 0.1, group="Advanced"), P("cz", "c_z", 250.0, 10, 1000, 10, group="Advanced"),
              P("CGD", "C_GD", 2.0, 1, 10, 0.5, group="Advanced"), P("m", "Yield cone size m", 0.01, 0.005, 0.05, 0.005, group="Advanced")]
    nG = 0.5
    CD = 0.16

    def ratios(self, p, e):
        q = self.p
        DR = (q["emax"] - e) / (q["emax"] - q["emin"])
        xi = q["R"] / max(q["Q"] - np.log(100 * p / PA), 0.5) - DR
        loose = xi > 0
        return xi, self.M * np.exp(-q["nb"] * (0.25 if loose else 1) * xi), self.M * np.exp(q["nd"] * (4 if loose else 1) * xi)

    def csl(self, p):
        q = self.p
        return q["emax"] - (q["emax"] - q["emin"]) * q["R"] / np.maximum(q["Q"] - np.log(100 * p / PA), 0.5)

    def prepare(self, p, sv):
        q = self.p
        DR = q["Dr"]
        self.M = 2 * np.sin(np.radians(q["phi"]))
        self.e0 = q["emax"] - DR * (q["emax"] - q["emin"])
        self.G0 = q["Go"] or 167 * np.sqrt(46 * DR**2 + 2.5)
        self.ho = q["ho"] or max((0.25 + DR) / 2, 0.3)
        xi, Mb, Md = self.ratios(p, self.e0)
        self.Ado = (np.arcsin(Mb / 2) - np.arcsin(self.M / 2)) / (0.4 * (Mb - Md)) if xi < 0 and Mb - Md > 1e-4 else 1.24
        self.zmax = min(0.7 * np.exp(-6.1 * xi), 20.0)
        self.Ce = float(np.interp(DR, [0.55, 0.75], [0.5, 0.2]))
        self.Ckaf = float(np.clip(5 + 220 * (DR - 0.26) ** 3, 4, 35))
        self.CDR = float(np.clip(5 + 25 * (DR - 0.35), 5, 10))
        self.pmin = max(0.05 * p, PA / 200)

    def hp(self, xi):
        return self.p["hpo"] * np.exp(-0.7 + 7.0 * max(0.5 - xi, 0) ** 2)

    def contraction(self, Adc, x2, y, xb, xi, p):
        fade = min(max((p / self.floor - 2) / 16, 0.0), 1.0)
        return min(Adc * x2, 1.5 * self.Ado) * y / (y + self.CD) * fade


class PM4Silt(_PM4):
    key, name = "pm4silt", "PM4Silt"
    state_label = "State parameter ξ"
    blurb = ("PM4Sand adapted to low-plasticity silt and clay whose behaviour follows undrained strength. You give sᵤ; the model places the critical state line to deliver it. "
             "Cyclic softening develops with p′ staying above a floor, so loops stay wider than in liquefied sand.")
    equations = [r"\xi=e-\Gamma+\lambda\ln p,\quad p_{cs}=2s_u/M", r"M^b=Me^{-n^{b,wet}\xi/\lambda}\ (\xi\ge0),\quad M^b=M\left(\frac{1+C_{Mb}}{p/p_{cs}+C_{Mb}}\right)^{n^{b,dry}}(\xi<0)", r"M^d=Me^{n^d\xi/\lambda}",
                 r"D=A_{dc}\left[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n+C_{in}\right]^2\frac{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n}{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n+C_D}C_{pmin}"]
    notes = ["The manual pairs sᵤ/σ′vc = 0.25, 0.50, 0.75 with G₀ = 588, 776, 913 and h_po = 20, 50, 60. This version follows the manual's cyclic strength curve at 0.25. It needs fewer cycles at 0.50 (about 65 to 85% of the manual's) and at 0.75 (about 40 to 75%).",
             "Monotonic undrained shear should level off at the sᵤ you typed in.",
             "Compare with PM4Sand under the same cyclic stress ratio: the pore pressure ratio stays below 1.",
             "Plane strain only. Teaching implementation, not the authors' DLL; post-shaking terms are left out. Do not use it for design."]
    refs = ["Boulanger & Ziotopoulou (2018), PM4Silt version 1, UCD/CGM-18/01", "OpenSees PM4Silt material (Chen & Arduino), source of φ′max = 60°"]
    params = [P("su", "Strength ratio sᵤ/σ′vc", 0.25, 0.1, 2.0, 0.05), P("Go", "Shear modulus coefficient G₀", 588.0, 50, 2000, 10), P("hpo", "Contraction rate h_po", 20.0, 0.1, 500, 1.0),
              P("nG", "n_G", 0.75, 0.3, 1, 0.05, group="Advanced"), P("ho", "h₀", 0.5, 0.1, 3, 0.05, group="Advanced"), P("e0", "e₀", 0.9, 0.4, 2, 0.05, group="Advanced"), P("lam", "λ", 0.06, 0.01, 0.4, 0.01, group="Advanced"),
              P("phi", "φ′cv (°)", 32.0, 20, 42, 0.5, group="Advanced"), P("phimax", "φ′max (°)", 60.0, 35, 60, 1, "Friction angle limit at p = 0. The manual gives no value; 60° is what the OpenSees version uses.", group="Advanced"), P("nbw", "nᵇ wet", 0.8, 0.01, 1, 0.05, group="Advanced"), P("nbd", "nᵇ dry", 0.5, 0.05, 2, 0.05, group="Advanced"), P("nd", "nᵈ", 0.3, 0, 2, 0.05, group="Advanced"),
              P("Ado", "A_do", 0.8, 0.1, 3, 0.05, group="Advanced"), P("nu", "Poisson's ratio ν", 0.3, 0, 0.45, 0.01, group="Advanced"), P("cz", "c_z", 100.0, 10, 1000, 10, group="Advanced"), P("CGD", "C_GD", 3.0, 1, 10, 0.5, group="Advanced"),
              P("m", "Yield cone size m", 0.01, 0.005, 0.05, 0.005, group="Advanced")]

    def prepare(self, p, sv):
        q = self.p
        self.M = 2 * np.sin(np.radians(q["phi"]))
        self.e0, self.nG, self.G0, self.ho, self.Ado = q["e0"], q["nG"], q["Go"], q["ho"], q["Ado"]
        rat = q["su"]
        self.pcs = 2 * rat * sv / self.M
        self.Gam = self.e0 + q["lam"] * np.log(self.pcs)
        self.CMb = 1 / ((2 * np.sin(np.radians(q["phimax"])) / self.M) ** (1 / q["nbd"]) - 1)
        self.zmax = float(np.clip(40 * rat, 10, 20))
        self.Ce = min(0.5 + 1.2 * mac(rat - 0.25), 1.3)
        self.Ckaf, self.CDR = 4.0, 3.0
        self.pmin = max(min(self.pcs / 8, p / 2), PA / 200)

    def csl(self, p):
        return self.Gam - self.p["lam"] * np.log(p) if hasattr(self, "Gam") else None

    def ratios(self, p, e):
        q = self.p
        x = (e - self.Gam + q["lam"] * np.log(p)) / q["lam"]
        if x >= 0:
            Mb = self.M * np.exp(-q["nbw"] * x)
        else:
            Mb = self.M * ((1 + self.CMb) / (np.exp(x) + self.CMb)) ** q["nbd"]
        return x * q["lam"], Mb, min(self.M * np.exp(q["nd"] * x), SQ2)

    def hp(self, xi):
        return self.p["hpo"] * np.exp(-0.7 + 0.2 * mac(3 - xi / self.p["lam"]) ** 2)

    def contraction(self, Adc, x2, y, xb, xi, p):
        a = 1 / (1 + (0.02 / max(abs(xb), 1e-6)) ** 4)
        b = 1 / (1 + (max(xi, 0) / self.p["lam"] / 0.1) ** 2)
        Cwet = max(min(a + b, 1.0), 1e-3)  # 0 on the bounding surface, loose of critical
        return min(Adc / Cwet * x2, self.Ado) * y / (y + self.CD) * self.cpmin(p)

    def cdz_min(self):
        return 0.02  # no limit in the manual; this only avoids dividing by zero

    def cpmin(self, p):
        return min(max((p - 2 * self.pmin) / (6 * self.pmin), 0.0), 1.0)

    def low_p(self, D, p, Mb, Md):
        if p < 2 * self.pmin:
            return min(D, -3.5 * self.Ado * mac(Mb - Md) * (2 * self.pmin - p) / self.pmin) if Mb > Md else min(D, 0.0)
        return D
