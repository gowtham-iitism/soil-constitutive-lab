"""PM4Sand (version 3.3), PM4Sand3D (version 1) and PM4Silt (version 2.1).

Equations follow the UC Davis manuals UCD/CGM-23/01, UCD/CGM-26/01 and
UCD/CGM-23/02. Where the PM4Silt manual gives no value, the open-source
OpenSees implementation by L. Chen and P. Arduino was used as the reference;
no code was copied.

In PM4Sand and PM4Silt p and s are IN-PLANE quantities: p = (sxx + syy)/2.
The out-of-plane stress is not part of these models; it is carried as the
in-plane mean so that the state can be drawn in principal stress space.
PM4Sand3D uses the full stress tensor.
"""
from __future__ import annotations

import numpy as np

from .engine import C3, Model, P, State, surface
from .sanisand import cube_trace, mac, square
from .tensor import I2, PA, SQ2, SQ23, dev, elastic_matrix, norm, tr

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
    sand = False  # PM4Sand rules at low pressure
    ng = 0.0
    CD = 0.1
    floor = PA / 200
    vol, nd = IP, 2  # normal components that make up p, and how many
    kr = 1 / SQ2  # |r| = kr M for a cone of slope M
    zs = SQ2  # fabric magnitudes are stored as |z| / zs
    near = 0.0  # least distance to the bounding surface used in K_p
    prev = "app"  # which starting point is kept as the previous one
    csr0 = 1.0  # stress-ratio factor on the elastic modulus at initialisation

    def init(self, sig0):
        p = 0.5 * (sig0[0] + sig0[1])
        sig0[2] = p
        r = s2(sig0) / p
        z = np.zeros(4)
        self.floor = max(p / 200, PA / 200)
        self.csr0 = 1.0
        self.prepare(p, sig0[1])
        # ain: true reversal point, app: apparent one, ainp: the previous apparent one
        a0 = self.start_back(p, r)
        k = dict(a=r, ain=a0, app=a0, ainp=a0, z=z, zin=z, zcum=0.0, zpk=self.zmax / 1e5, pzp=p / 100, zxp=self.zmax * p / 50, amin=a0, amax=a0, turned=False)
        self.csr0 = self.csr(State(sig0, np.zeros(4), self.e0, self.e0, k), self.pp(sig0))
        return self.e0, k

    def start_back(self, p, r):
        """Start no higher than 0.9 M^b, or shearing could not begin."""
        top = 0.9 * self.ratios(p, self.e0)[1] * self.kr
        return r * min(1.0, top / max(norm(r), 1e-12))

    @property
    def width(self):
        return self.p["m"] * self.kr

    pmean = staticmethod(lambda sig: 0.5 * (sig[0] + sig[1]))
    sdev = staticmethod(s2)

    def pp(self, sig):
        return max(self.pmean(sig), self.floor)

    def shape(self, n, p, e):
        """Lode-angle factor on M^b and M^d (none in the plane-strain models)."""
        return 1.0

    def flow_dev(self, n, g, p, e):
        return n

    def void(self, st):
        """Void ratio used to find the state."""
        return st.e

    def csr(self, st, p):
        Mb = self.ratios(p, self.void(st))[1]
        return 1 - 0.5 * min(SQ2 * norm(s2(st.sig)) / p / Mb, 1.0) ** 4

    def moduli(self, st):
        q, k = self.p, st.k
        p = self.pp(st.sig)
        zr = k["zcum"] / self.zmax
        G = self.G0 * PA * (p / PA) ** self.nG * min(self.csr(st, p) / self.csr0, 1.0) * (1 + zr) / (1 + zr * q["CGD"])
        return 2 * (1 + q["nu"]) / (3 * (1 - 2 * q["nu"])) * G, G

    def De(self, st):
        K, G = self.moduli(st)
        return K * VOL2 + 2 * G * DEV2 + K * ZZ

    def yields(self, sig, st):
        p = self.pmean(sig)
        return np.array([norm(self.sdev(sig) - p * st.k["a"]) - self.width * p])

    def apparent(self, a, k, n, lo, hi):
        """Start of loading used for K_p and D. Reversal without a change of
        sign: the smallest value reached so far, never past zero (Fig. 2.5)."""
        return np.where(n > 0, np.maximum(lo, 0), np.minimum(hi, 0)) if a[3] * k["app"][3] > 0 else a

    def during(self, a, k, n):
        """Change to the apparent starting point between reversals."""
        return k

    def mech(self, i, st, n):
        q, k = self.p, st.k
        p = self.pp(st.sig)
        r = self.sdev(st.sig) / p
        if (k["a"] - k["ain"]) @ n < 0:  # the loading direction has reversed
            a, app = k["a"], k["app"]
            lo = np.where(app > 0, np.minimum(k["amin"], a), k["amin"])
            hi = np.where(app > 0, k["amax"], np.maximum(k["amax"], a))
            new = self.apparent(a, k, n, lo, hi)
            k = {**k, "ainp": k[self.prev], "ain": a, "app": new, "zin": k["z"], "amin": lo, "amax": hi, "turned": True}
        a, m, z = k["a"], q["m"], k["z"]
        k = self.during(a, k, n)
        kr, zs = self.kr, self.zs
        xi, Mb, Md = self.ratios(p, self.void(st))
        g = self.shape(n, p, self.void(st))
        Mb, Md = g * Mb, g * Md
        gn = g ** -self.ng if g != 1 else 1.0
        zmax, zcum, zpk = self.zmax, k["zcum"], k["zpk"]
        ab, ad, an = (Mb - m) * kr, (Md - m) * kr, a @ n
        K, G = self.moduli(st)
        xtrue, xin = mac((a - k["ain"]) @ n), mac((a - k["app"]) @ n)
        # inside the previous loop the plastic modulus starts from the true reversal
        crev = (xin + self.ho / 200) / (xtrue + self.ho / 200) if (a - k["ainp"]) @ n <= 0 else 1.0
        zn = z @ n
        # plastic modulus
        ho = self.ho
        xb = ab - an
        Cz1, Cz2 = zpk / (zcum + zmax / 5), zpk / (zcum + zmax / 100)
        Cp2 = mac(k["pzp"] - p) / (mac(k["pzp"] - p) + self.pzp_ref)
        Cka = 1 + self.Ckaf / (1 + (2.5 * xtrue) ** 2) * Cp2 * Cz1
        den = (np.exp(xin) - 1 + ho / 200) * (1 + SQ2 * zs * zpk / zmax * mac(xb) * np.sqrt(max(1 - Cz2, 0)))
        side, dist = float(xb > 0), max(abs(xb), 1e-8)
        if self.near:
            side, dist = 1.0, max(xb, self.near)
        Kp = G * ho * gn * side * np.sqrt(dist) / den * Cka * crev
        # dilatancy
        Czin1 = 1 - np.exp(-2 * abs(k["zin"] @ n - zn) / zmax)
        Crot1 = 1 + SQ2 * mac(-zn) / zmax * (1 - Czin1) if self.sand or xi <= 0 else 1.0
        adR = (Md / Crot1 - m) * kr
        Cpmin = self.cpmin(p)
        if adR - an < 0:
            Cpzp = 1 / (1 + (2.5 * p / k["pzp"]) ** 5) if k["pzp"] > 0 else 0.0
            w = (zcum - zpk) / (3 * zmax)
            Czin2 = (1 + Czin1 * w) / (1 + 3 * Czin1 * w)
            fz = max(1 - mac(-zn) / (zs * zpk), 0.0) ** 3 if zpk > 0 else 1.0
            Ad = self.Ado * gn * Czin2 / (zs**2 / 2 * zcum**2 / zmax * fz * self.Ce**2 * Cpzp * (Cpmin if self.sand else 1.0) * Czin1 + 1)
            Dn = -Ad * mac(an - ad)
            Dr = Ad * mac(-zn) / (zs * zmax) * (adR - an) / self.CDR
            Mcur = norm(r) / kr
            D = Dn if Dn < Dr else Dn + (Dr - Dn) * mac(Mb - Mcur) / (mac(Mb - Mcur) + 0.01)
        else:
            Crot2 = 1 - Cz2
            Cdz = max((1 - Crot2 * zs * zpk / zmax) * zmax / (zmax + Crot2 * zcum), self.cdz_min())
            Cin = SQ2 * mac(zn) / zmax
            Adc = self.Ado * gn * (1 + mac(zn)) / (self.hp(xi) * Cdz)
            Kp = max(Kp, 0.0)
            D = self.contraction(Adc, (xin + Cin) ** 2, mac(ad - an), xb, xi, p)
        D = self.low_p(D, p, Mb, Md)
        nf = n - self.vol * (an + m * kr) / self.nd
        rdev = self.flow_dev(n, g, p, self.void(st))
        rr = rdev + self.vol * D / self.nd
        xs = max(xb, self.near) if self.near else xb if abs(xb) > 1e-4 else 1e-4
        da = Kp / (p * xs) * (ab * n - a)

        def apply(lam):
            s = k
            new = {**s, "a": s["a"] + lam * da}
            if ad - an < 0 and D < 0 and lam > 0:
                cz = self.cz / (1 + mac(s["zcum"] * zs / (2 * SQ2 * zmax) - 1))
                znew = s["z"] + (1 - np.exp(-cz * lam)) * (-zmax * n - s["z"])
                size = norm(znew) / zs
                new.update(z=znew, zcum=s["zcum"] + norm(znew - s["z"]) / zs, zpk=max(s["zpk"], size))
                if size * p > s["zxp"]:
                    new.update(zxp=size * p, pzp=p)
            st.k = new

        return nf, rr, p * (da @ n), apply, rdev, da

    def low_p(self, D, p, Mb, Md):
        if D < 0 and p < 2 * self.floor:
            return min(D, -3.5 * self.Ado * mac(Mb - Md) * (2 * self.floor - p) / self.floor)
        return D

    def cdz_min(self):
        return 1 / (1 + self.zmax / 2)

    def cpmin(self, p):
        return 1 / (1 + (self.pmin / p) ** 2)

    def correct(self, st, active):
        p = max(self.pmean(st.sig), self.floor)
        s = self.sdev(st.sig)
        if active:
            self.hold(st, p)
        st.sig = s + p * I2
        st.k = {**st.k, "a": self.sdev(st.k["a"])}
        v = s / p - st.k["a"]
        d, rad = norm(v), self.width
        if d > rad:
            st.sig = p * (I2 + st.k["a"] + v / d * rad)

    def hold(self, st, p):
        """Keep the cone inside the greater of the bounding and dilatancy
        surfaces, which shrink towards critical state while K_p = 0."""
        _, Mb, Md = self.ratios(p, self.void(st))
        a = st.k["a"]
        size = norm(a)
        if size > 0:
            top = (max(Mb, Md) * self.shape(a / size, p, self.void(st)) - self.p["m"]) * self.kr
            if size > top:
                st.k = {**st.k, "a": a * top / size}

    def surfaces(self, st, pmax):
        xi, Mb, Md = self.ratios(self.pp(st.sig), self.void(st))
        P_ = np.linspace(0, pmax, 8)
        c = np.sqrt(3) / 2  # M is defined on (s1 - s3)/p, the plots use q = sqrt(3 J2)
        return [surface("yield", "Yield cone", P_, c * self.p["m"] * P_, None, st.k["a"]), surface("bounding", "Bounding surface", P_, c * Mb * P_), surface("dilatancy", "Dilatancy surface", P_, c * Md * P_), surface("critical", "Critical state surface", P_, c * self.M * P_)]

    def internals(self, st):
        xi, Mb, Md = self.ratios(self.pp(st.sig), self.void(st))
        return {self.state_label: xi, "Bounding ratio Mᵇ": Mb, "Dilatancy ratio Mᵈ": Md, "Fabric magnitude |z|/√2": norm(st.k["z"]) / self.zs, "Cumulative fabric z_cum": st.k["zcum"]}


class PM4Sand(_PM4):
    key, name = "pm4sand", "PM4Sand"
    state_label = "Relative state parameter ξ_R"
    blurb = ("SANISAND rebuilt for earthquake engineering practice. Three main inputs (relative density, shear modulus, contraction rate) are enough; everything else has "
             "defaults tuned to liquefaction correlations. Fabric history terms let shear strain keep accumulating after liquefaction.")
    equations = [r"\xi_R=\frac{R}{Q-\ln(100p/p_A)}-D_R,\quad M^b=Me^{-n^b\xi_R},\quad M^d=Me^{n^d\xi_R}", r"K_p=Gh_o\frac{[(\boldsymbol\alpha^b-\boldsymbol\alpha):\mathbf n]^{0.5}}{\exp[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n]-1+C_{\gamma1}}\cdot\frac{C_{K\alpha}}{1+C_{Kp}\frac{z_{peak}}{z_{max}}\langle\cdot\rangle\sqrt{1-C_{zpk2}}}",
                 r"D=A_{dc}\left[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n+C_{in}\right]^2\frac{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n}{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n+C_D}\ (\text{contraction})", r"d\mathbf z=-\frac{c_z}{1+\langle z_{cum}/2z_{max}-1\rangle}\frac{\langle-d\varepsilon_v^p\rangle}{D}(z_{max}\mathbf n+\mathbf z)"]
    notes = ["Version 3.3. The manual pairs D_R = 35, 55, 75 % with G₀ = 477, 677, 906 and h_po = 0.52, 0.40, 0.62, targeting CRR of 0.090, 0.147 and 0.312 (3% strain in 15 cycles). This version takes about 14, 14 and 13 cycles at K₀ = 0.5.",
             "Plane strain only. For triaxial tests use PM4Sand3D.",
             "Teaching implementation of the published equations, not the authors' DLL: post-shaking reconsolidation is left out. Do not use it for design."]
    refs = ["Boulanger & Ziotopoulou (2023), PM4Sand version 3.3, UCD/CGM-23/01"]
    params = [P("Dr", "Relative density D_R", 0.55, 0.15, 0.95, 0.05), P("Go", "Shear modulus G₀ (0 = from D_R)", 0.0, 0, 2000, 10), P("hpo", "Contraction rate h_po", 0.40, 0.01, 20.0, 0.05),
              P("ho", "h₀ (0 = default)", 0.0, 0, 3, 0.05, group="Advanced"), P("emax", "e_max", 0.8, 0.5, 1.5, 0.01, group="Advanced"), P("emin", "e_min", 0.5, 0.2, 0.9, 0.01, group="Advanced"),
              P("nb", "nᵇ", 0.5, 0, 2, 0.05, group="Advanced"), P("nd", "nᵈ", 0.1, 0, 2, 0.05, group="Advanced"), P("phi", "φ′cv (°)", 33.0, 20, 42, 0.5, group="Advanced"), P("nu", "Poisson's ratio ν", 0.3, 0, 0.45, 0.01, group="Advanced"),
              P("Q", "Bolton Q", 10.0, 5, 12, 0.5, group="Advanced"), P("R", "Bolton R", 1.5, 0.5, 3, 0.1, group="Advanced"), P("cz", "c_z", 250.0, 10, 1000, 10, group="Advanced"),
              P("CGD", "C_GD", 2.0, 1, 10, 0.5, group="Advanced"), P("m", "Yield cone size m", 0.01, 0.005, 0.05, 0.005, group="Advanced")]
    nG = 0.5
    sand = True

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
        self.pmin = max(0.05 * p, 10 * self.floor)  # p_min2 of the manual
        self.pzp_ref = self.floor
        self.cz = q["cz"]

    def hp(self, xi):
        return self.p["hpo"] * np.exp(-0.7 + 7.0 * max(0.5 - xi, 0) ** 2)

    def contraction(self, Adc, x2, y, xb, xi, p):
        fade = min(max((p / self.floor - 2) / 16, 0.0), 1.0)
        return min(Adc * x2, 1.5 * self.Ado) * y / (y + self.CD) * fade


class PM4Sand3D(PM4Sand):
    key, name = "pm4sand3d", "PM4Sand3D"
    family = "Bounding surface, 3D, earthquake loading"
    plane_strain_only = False
    blurb = ("PM4Sand extended to general stress states, so the same sand can be taken through triaxial and simple shear tests. The bounding and dilatancy surfaces become "
             "rounded triangles in the π-plane: the sand is weaker in triaxial extension than in compression, and cyclic triaxial strain drifts towards extension.")
    equations = [r"M^b=M\,g\,e^{-n^b\xi_R},\quad M^d=M\,g\,e^{n^d\xi_R},\quad M=\frac{6\sin\phi'_{cv}}{3-\sin\phi'_{cv}}", r"g(\theta,c)=\frac{2^{1/4}c}{\left[(1+c^4)-(1-c^4)\cos3\theta\right]^{1/4}},\quad c=0.91-0.15\,M^b_{TC}\ge0.64",
                 r"K_p=Gh_og^{-n_g}\frac{[(\boldsymbol\alpha^b-\boldsymbol\alpha):\mathbf n]^{0.5}}{\exp[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n]-1+C_{\gamma1}}\cdot\frac{C_{K\alpha}}{1+C_{Kp}\frac{z_{peak}}{z_{max}}\langle\cdot\rangle\sqrt{1-C_{zpk2}}}",
                 r"D=\frac{A_{do}\,g^{-n_g}(1+\langle\mathbf z:\mathbf n\rangle)}{h_pC_{dz}}\left[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n+C_{in}\right]^2\frac{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n}{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n+C_D}\ (\text{contraction})"]
    notes = ["The manual pairs D_R = 35, 55, 75 % with G₀ = 504, 717, 943 and h_po = 0.22, 0.20, 0.15. h_po is not the same number as in the plane strain model.",
             "Checked against the manual: drained peak strengths agree within about 5%. Cyclic triaxial tests at the middle stress ratios take about 9, 11 and 16 cycles to 3% strain, against 10, 7 and 12. The curves are not matched as well at low stress ratios: loose sand fails too early, and dense sand needs far more cycles than the manual shows.",
             "In undrained cyclic simple shear this version takes about 20 and 18 cycles at D_R = 35 and 55 %, against 15. Dense sand (75 %) fails too early, in about 9; h_po = 0.40 brings it back to 15.",
             "The manual does not say how the starting point of loading changes when a back-stress component passes through zero. The rule used here was chosen because it follows the manual's cyclic figures.",
             "The flow direction uses factors B and C with the sign printed in the manual. Its own Lode function gives the opposite sign, but only the printed one reproduces its figures. It makes no difference in triaxial tests.",
             "Cyclic tests on dense sand can take up to a minute. Teaching implementation, not the authors' DLL: post-shaking reconsolidation is left out. Do not use it for design."]
    refs = ["Kippen, Boulanger & Ziotopoulou (2026), PM4Sand3D version 1, UCD/CGM-26/01", "Loukidis & Salgado (2009), Lode-angle function g"]
    params = [P(**{**q.__dict__, **dict(hpo=dict(default=0.20), phi=dict(default=32.0, label="φ′cv, triaxial compression (°)"), cz=dict(default=0.0, lo=0.0, label="c_z (0 = from D_R)")).get(q.key, {})}) for q in PM4Sand.params] + [
        P("c", "Extension/compression ratio c (0 = default)", 0.0, 0, 1, 0.01, group="Advanced"), P("ng", "Lode exponent n_g (0 = from D_R)", 0.0, 0, 1.5, 0.05, group="Advanced")]
    vol, nd = I2, 3
    kr = SQ23
    zs = 1.0
    prev = "ain"
    near = 0.005  # with K_p = 0 the loading direction is not unique in simple shear
    De = Model.De
    pmean = staticmethod(lambda sig: tr(sig) / 3)
    sdev = staticmethod(dev)

    def prepare(self, p, sv):
        q = self.p
        super().prepare(p, sv)
        DR = q["Dr"]
        s = np.sin(np.radians(q["phi"]))
        self.M = 6 * s / (3 - s)
        self.G0 = q["Go"] or 177 * np.sqrt(46 * DR**2 + 2.5)
        xi, Mb, Md = self.ratios(p, self.e0)
        slope = lambda M: np.arcsin(3 * M / (6 + M))
        self.Ado = 3.125 * (slope(Mb) - slope(self.M)) / (Mb - Md) if xi < 0 and Mb - Md > 1e-4 else 1.04
        self.Ce = max(50 * np.exp(-11.5 * (DR - 0.35)), 0.3)
        self.Ckaf = float(np.clip(1 + 600 * (DR - 0.37) ** 3, 3, 50))
        self.cz = q["cz"] or float(np.interp(DR, [0.35, 0.75], [100, 400]))
        self.ng = q["ng"] or min(0.5 * (2.35 - DR), 1.0)

    def hp(self, xi):
        return self.p["hpo"] * np.exp(0.9 + 6.1 * max(0.5 - xi, 0) ** 2.1)

    def _c(self, p, e):
        return self.p["c"] or max(0.91 - 0.15 * self.ratios(p, e)[1], 0.64)

    def shape(self, n, p, e):
        c4 = self._c(p, e) ** 4
        c3 = np.clip(np.sqrt(6.0) * cube_trace(n), -1.0, 1.0)
        return float((2 * c4 / (1 + c4 - (1 - c4) * c3)) ** 0.25)

    def flow_dev(self, n, g, p, e):
        """Equations 36 and 37 as printed, with (c^4 - 1)/c^4. Differentiating
        the manual's own g gives the opposite sign, which is also the one in
        Dafalias & Manzari (2004). The printed sign is kept because only it
        reproduces the manual's simple shear and plane strain figures. The two
        agree in triaxial tests."""
        c4 = self._c(p, e) ** 4
        x = 0.375 * (c4 - 1) / c4 * g**4
        c3 = np.sqrt(6.0) * cube_trace(n)
        return (1 + x * c3) * n - np.sqrt(6.0) * x * (square(n) - I2 / 3)

    def csr(self, st, p):
        """Loose of critical, M^d replaces M^b."""
        s = dev(st.sig)
        size = norm(s)
        if size < 1e-9:
            return 1.0
        xi, Mb, Md = self.ratios(p, self.void(st))
        top = (Mb if xi < 0 else Md) * self.shape(s / size, p, st.e)
        return 1 - 0.5 * min(size / p / self.kr / top, 1.0) ** 4

    def start_back(self, p, r):
        size = norm(r)
        if size < 1e-12:
            return r
        top = 0.9 * self.ratios(p, self.e0)[1] * self.shape(r / size, p, self.e0) * self.kr
        return r * min(1.0, top / size)

    def apparent(self, a, k, n, lo, hi):
        """Fig. 2.11, per component: loading away from zero starts from the
        smallest value ever reached, never past zero; loading towards zero
        starts from the reversal point."""
        out = np.where(n > 0, np.maximum(lo, 0), np.minimum(hi, 0))
        return np.where(a * n > 0, out, a)

    def during(self, a, k, n):
        """The manual does not say what happens when a component crosses zero
        between reversals. Its cyclic figures are followed best if the
        normal components are then restarted from zero (they drive triaxial
        tests) and the shear component is not (it drives simple shear)."""
        if not k["turned"]:  # still on first loading
            return k
        app = self.apparent(a, k, n, k["amin"], k["amax"])
        app = np.where(a * n > 0, app, k["ain"])
        app[3] = k["app"][3]
        return {**k, "app": app}

    def surfaces(self, st, pmax):
        p = self.pp(st.sig)
        xi, Mb, Md = self.ratios(p, self.void(st))
        c4 = self._c(p, st.e) ** 4
        g = (2 * c4 / (1 + c4 - (1 - c4) * C3)) ** 0.25
        P_ = np.linspace(0, pmax, 8)
        return [surface("yield", "Yield cone", P_, self.p["m"] * P_, None, st.k["a"]), surface("bounding", "Bounding surface", P_, Mb * P_, g), surface("dilatancy", "Dilatancy surface", P_, Md * P_, g), surface("critical", "Critical state surface", P_, self.M * P_, g)]

    def internals(self, st):
        d = super().internals(st)
        return {k.replace("|z|/√2", "|z|"): v for k, v in d.items()}


class PM4Silt(_PM4):
    key, name = "pm4silt", "PM4Silt"
    state_label = "State parameter ξ"
    blurb = ("PM4Sand adapted to low-plasticity silt and clay whose behaviour follows undrained strength. You give sᵤ; the model places the critical state line to deliver it. "
             "Cyclic softening develops with p′ staying above a floor, so loops stay wider than in liquefied sand.")
    equations = [r"\xi=e-\Gamma+\lambda\ln p,\quad p_{cs}=2s_u/M", r"M^b=Me^{-n^{b,wet}\xi/\lambda}\ (\xi\ge0),\quad M^b=M\left(\frac{1+C_{Mb}}{p/p_{cs}+C_{Mb}}\right)^{n^{b,dry}}(\xi<0)", r"M^d=Me^{n^d\xi/\lambda}",
                 r"D=A_{dc}\left[(\boldsymbol\alpha-\boldsymbol\alpha_{in}):\mathbf n+C_{in}\right]^2\frac{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n}{(\boldsymbol\alpha^d-\boldsymbol\alpha):\mathbf n+C_D}C_{pmin}"]
    notes = ["Version 2.1. The manual pairs sᵤ/σ′vc = 0.25, 0.50, 0.75 with G₀ = 500, 660, 780, h_po = 20, 50, 80 and K₀ = 0.5, 0.75, 1.0. Change all of them together.",
             "Checked against the manual's figures: undrained and drained strengths agree within a few percent, and cycles to 3% strain mostly within about 15% at sᵤ/σ′vc = 0.25 and 0.50. At 0.75 without static shear it needs about 30% fewer cycles, which is a few percent in cyclic strength.",
             "Monotonic undrained shear should level off at the sᵤ you typed in. Set F_su below 1 to cut the strength halfway through the test, as after an earthquake. The strength drops to the right level, but at a smaller strain than in the manual.",
             "Choose the loading 'Cyclic, then reconsolidate' in undrained simple shear to see the settlement after shaking. C_GC controls how large it is.",
             "Compare with PM4Sand under the same cyclic stress ratio: the pore pressure ratio stays below 1.",
             "The manual gives no value for φ′max; 60° is from the OpenSees version and gives the manual's drained peak strength.",
             "Plane strain only, as in the manual. There is no cap, so do not use it for consolidation settlement or strength gain. Teaching implementation, not the authors' DLL. Do not use it for design."]
    refs = ["Boulanger & Ziotopoulou (2023, revised 2024), PM4Silt version 2.1, UCD/CGM-23/02", "OpenSees PM4Silt material (Chen & Arduino), source of φ′max = 60°"]
    params = [P("su", "Strength ratio sᵤ/σ′vc", 0.25, 0.1, 2.0, 0.05), P("Go", "Shear modulus coefficient G₀", 500.0, 50, 2000, 10), P("hpo", "Contraction rate h_po", 20.0, 0.1, 500, 1.0),
              P("nG", "n_G", 0.75, 0.3, 1, 0.05, group="Advanced"), P("ho", "h₀", 0.5, 0.1, 3, 0.05, group="Advanced"), P("e0", "e₀", 0.9, 0.4, 2, 0.05, group="Advanced"), P("lam", "λ", 0.06, 0.01, 0.4, 0.01, group="Advanced"),
              P("phi", "φ′cv (°)", 32.0, 20, 42, 0.5, group="Advanced"), P("phimax", "φ′max (°)", 60.0, 35, 60, 1, "Friction angle limit at p = 0. The manual gives no value; 60° is what the OpenSees version uses.", group="Advanced"), P("nbw", "nᵇ wet", 0.8, 0.01, 1, 0.05, group="Advanced"), P("nbd", "nᵇ dry", 0.5, 0.05, 2, 0.05, group="Advanced"), P("nd", "nᵈ", 0.3, 0, 2, 0.05, group="Advanced"),
              P("Ado", "A_do", 0.8, 0.1, 3, 0.05, group="Advanced"), P("nu", "Poisson's ratio ν", 0.3, 0, 0.45, 0.01, group="Advanced"), P("cz", "c_z", 100.0, 10, 1000, 10, group="Advanced"), P("CGD", "C_GD", 3.0, 1, 10, 0.5, group="Advanced"),
              P("m", "Yield cone size m", 0.01, 0.005, 0.05, 0.005, group="Advanced")]

    params.insert(-1, P("rumax", "r_u,max (0 = default)", 0.0, 0, 0.99, 0.05, "Limit on the excess pore pressure, as a fraction of the starting p′. 0 uses p_min = p_cs/8.", group="Advanced"))
    params.insert(-1, P("Fsu", "Post-shaking strength factor F_su", 1.0, 0.1, 1.0, 0.1, "Below 1, sᵤ is multiplied by this halfway through a monotonic test, as at the end of shaking.", group="Advanced"))
    params.insert(-1, P("CGC", "Reconsolidation factor C_GC", 2.0, 1, 10, 0.5, "Larger values give more settlement in the reconsolidation test.", group="Advanced"))
    near = 0.005  # keeps the loading direction unique in drained shear of loose silt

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
        self.cz = q["cz"]
        self.pmin = self.pzp_ref = max((1 - q["rumax"]) * p / 2 if q["rumax"] else min(self.pcs / 8, p / 2), PA / 200)

    def void(self, st):
        """F_su moves the critical state line; the same as moving e the other way."""
        return st.e + st.k.get("shift", 0.0)

    def weaken(self, st):
        """Post-shaking strength factor (Eq. 89): s_u becomes F_su times s_u."""
        st.k = {**st.k, "shift": -self.p["lam"] * np.log(self.p["Fsu"])}

    def after_shaking(self, st):
        """Softer elastic moduli from here on (PostShake = 1)."""
        st.k = {**st.k, "post": True}

    def moduli(self, st):
        K, G = super().moduli(st)
        if st.k.get("post"):  # Eqs. 90 to 93
            p, z = self.pp(st.sig), st.k["zcum"]
            Gc = 8 * p / self.p["lam"] / (1 + (self.p["CGC"] - 1) * z / (z + self.zmax))
            Mcur = SQ2 * norm(s2(st.sig)) / p
            f = 1 - (1 - Gc / G) * mac(1 - Mcur / self.ratios(p, self.void(st))[2]) ** 0.25
            K, G = f * K, f * G
        return K, G

    def csl(self, p):
        return self.Gam - self.p["lam"] * np.log(p) if hasattr(self, "Gam") else None

    def ratios(self, p, e):
        q = self.p
        x = (e - self.Gam + q["lam"] * np.log(p)) / q["lam"]
        if x >= 0:
            Mb = self.M * np.exp(-q["nbw"] * x)
        else:
            Mb = self.M * ((1 + self.CMb) / (np.exp(x) + self.CMb)) ** q["nbd"]
        return x * q["lam"], Mb, self.M * np.exp(q["nd"] * x)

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
