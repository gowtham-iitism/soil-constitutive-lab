"""Checks against closed-form results and published simulations.

Run with:  python -m pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soilmodels import MODELS, TESTS, Setup, run  # noqa: E402


def go(key, setup, **par):
    return run(MODELS[key](**par), setup).out


def cycles_to(o, level=3.0):
    g = np.abs(o["gamma"])
    assert g.max() >= level, "never reached the strain level"
    return o["cyc"][np.argmax(g >= level)]


# --- closed-form strengths ---------------------------------------------------
S30, C30 = 0.5, np.sqrt(3) / 2


def test_mohr_coulomb_compression_and_extension():
    k = 2 * 5 * C30
    assert go("mc", Setup("txcd"), phi=30.0, c=5.0)["q"][-1] == pytest.approx((2 * 100 * S30 + k) / (1 - S30), rel=2e-3)
    assert -go("mc", Setup("txcd", mode="extension"), phi=30.0, c=5.0)["q"][-1] == pytest.approx((2 * 100 * S30 + k) / (1 + S30), rel=2e-3)


@pytest.mark.parametrize("p0", [50.0, 200.0])
def test_tresca_is_pressure_independent(p0):
    assert go("tresca", Setup("txcd", sv0=p0), su=40.0)["q"][-1] == pytest.approx(80.0, rel=2e-3)


def test_drucker_prager_matches_where_it_was_told_to():
    mc = {m: abs(go("mc", Setup("txcd", mode=m), phi=30.0, c=5.0)["q"][-1]) for m in ("mono", "extension")}
    dp = lambda m, at: abs(go("dp", Setup("txcd", mode=m), phi=30.0, c=5.0, match=at)["q"][-1])  # noqa: E731
    assert dp("mono", "Triaxial compression") == pytest.approx(mc["mono"], rel=3e-3)
    assert dp("extension", "Triaxial extension") == pytest.approx(mc["extension"], rel=3e-3)
    assert dp("extension", "Triaxial compression") > 1.2 * mc["extension"]


def test_smooth_cones_against_mohr_coulomb():
    tx = lambda k, m: abs(go(k, Setup("txcd", mode=m), phi=33.0, c=0.0, A=0.0)["q"][-1])  # noqa: E731
    mc = lambda m: abs(go("mc", Setup("txcd", mode=m), phi=33.0, c=0.0)["q"][-1])  # noqa: E731
    assert tx("mn", "mono") == pytest.approx(mc("mono"), rel=5e-3)
    assert tx("mn", "extension") == pytest.approx(mc("extension"), rel=5e-3)
    assert tx("ld", "mono") == pytest.approx(mc("mono"), rel=5e-3)
    assert tx("ld", "extension") > 1.05 * mc("extension")


# --- Modified Cam Clay ---------------------------------------------------------
def test_mcc_critical_states():
    M = 1.0
    d = go("mcc", Setup("txcd", strain=39.0))
    assert 0.95 * M < d["eta"][-1] < M  # approaches M asymptotically
    assert d["p"][-1] == pytest.approx(100 + d["q"][-1] / 3, rel=1e-3)
    u = go("mcc", Setup("txcu"))
    assert u["p"][-1] == pytest.approx(100 * 0.5 ** (1 - 0.04 / 0.20), rel=5e-3)  # exact undrained solution
    assert u["q"][-1] == pytest.approx(M * u["p"][-1], rel=5e-3)


def test_mcc_isotropic_lines():
    o = go("mcc", Setup("iso", smax=800))
    assert (o["e"][0] - o["e"][-1]) / np.log(8) == pytest.approx(0.20, rel=5e-3)


# --- Hardening Soil --------------------------------------------------------------
def secant_E50(m, s3=100.0):
    r = run(m, Setup("txcd", sv0=s3, strain=5.0))
    half = 0.5 * float(m.qf(s3))
    return half / np.interp(half, r.sig[:, 1] - r.sig[:, 0], r.eps[:, 1])


def test_hs_reference_moduli_and_strength():
    """Normally consolidated soil returns the input E50, Eoed and K0nc."""
    o = go("hs", Setup("txcd"), c=0.1)
    m = MODELS["hs"](c=0.1)
    qf = (0.1 / np.tan(np.radians(35)) + 100) * 2 * np.sin(np.radians(35)) / (1 - np.sin(np.radians(35)))
    assert o["qabs"].max() == pytest.approx(qf, rel=5e-3)
    assert secant_E50(m) == pytest.approx(30000, rel=0.03)
    r = run(m, Setup("oed", sv0=40, K0=0.43, smax=110)).out
    a, b = np.searchsorted(r["sv"], [90, 108])
    assert (r["sv"][b] - r["sv"][a]) / (r["ea"][b] - r["ea"][a]) * 100 == pytest.approx(30000, rel=0.06)
    assert (r["sh"][b] - r["sh"][a]) / (r["sv"][b] - r["sv"][a]) == pytest.approx(0.43, abs=0.03)


DENSE = dict(E50=30000.0, Eoed=30000.0, Eur=90000.0, m=0.55, c=0.0, phi=42.0, psi=16.0, nu=0.25, K0nc=0.40)
LOOSE = dict(E50=12000.0, Eoed=16000.0, Eur=60000.0, m=0.75, c=0.0, phi=34.0, psi=0.0, nu=0.25, K0nc=0.44)
CLAY = dict(E50=2150.0, Eoed=1050.0, Eur=11500.0, m=0.8, c=0.0, phi=20.0, psi=0.0, nu=0.2, K0nc=0.66)


@pytest.mark.parametrize("par,Ei,alpha,KsKc", [(DENSE, 65488, 1.47, 1.84), (LOOSE, 23800, 1.56, 2.01), (CLAY, 14050, 0.78, 4.76)])
def test_hs_internal_parameters(par, Ei, alpha, KsKc):
    """Benz (2007), Table D.1: dense and loose Hostun sand, Kaolin clay."""
    m = MODELS["hs"](**par)
    assert m.Ei == pytest.approx(Ei, rel=0.10)
    assert m.alpha == pytest.approx(alpha, rel=0.05)
    Ks = par["Eur"] / (3 * (1 - 2 * par["nu"]))
    assert 1 + Ks / m.Hc == pytest.approx(KsKc, rel=0.06)


def test_hs_reports_parameters_that_cannot_be_met():
    assert MODELS["hs"]().advice == "" and MODELS["hss"]().advice == ""
    assert MODELS["hs"](phi=15.0).advice  # K0 = 0.43 lies outside failure at 15 degrees


def test_hss_modulus_reduction():
    """Benz (2007), Fig. 8.2: secant G in first loading stays near the Santos & Correia curve."""
    r = run(MODELS["hss"](**DENSE, G0=108000.0, g07=0.02), Setup("txcd", strain=0.3))
    g, q = r.eps[:, 1] - r.eps[:, 0], r.sig[:, 1] - r.sig[:, 0]
    for x in (2.5e-5, 1e-4, 3e-4, 6.5e-4, 1.3e-3):
        assert np.interp(x, g, q) / (2 * x) == pytest.approx(108000 / (1 + 0.385 * x / 2e-4), rel=0.18)


def test_hss_strain_history():
    m = MODELS["hss"](c=0.1)
    h = np.zeros((3, 3))
    d = np.array([-0.5e-4, 1e-4, -0.5e-4, 0.0])  # triaxial compression, shear strain 1.5e-4 per step
    for _ in range(4):
        _, g, h = m._history(h, d)
    assert g == pytest.approx(6e-4, rel=1e-3)
    assert m._history(h, -d)[0] == pytest.approx(0.0, abs=1e-9)  # full reversal: memory erased
    side = np.array([0.0, 1e-4, -1e-4, 0.0])  # both active directions continue
    assert 0 < m._history(h, side)[0] < 6e-4
    part = np.array([0.7e-4, 1e-4, -1.7e-4, 0.0])  # x reverses, y and z continue
    assert 0 < m._history(h, part)[0] < 6e-4
    c, sn = np.cos(0.7), np.sin(0.7)  # same result in rotated axes
    Q = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
    M = Q @ np.diag(part[:3]) @ Q.T
    turned = np.array([M[0, 0], M[1, 1], M[2, 2], np.sqrt(2) * M[0, 1]])
    assert m._history(Q @ h @ Q.T, turned)[1] == pytest.approx(m._history(h, part)[1], rel=1e-6)


def test_hss_starts_at_G0_and_shows_hysteresis():
    par = dict(c=0.1, OCR=20.0)
    s = Setup("dssd", mode="cyc_strain", amp=0.02, cycles=3)
    o = go("hss", s, **par)
    assert o["internals"]["Elastic shear modulus G (MPa)"][0] == pytest.approx(120, rel=0.01)
    first = o["tau"][1] / (o["gamma"][1] / 100)  # elastic plus a little plastic strain
    assert 0.7 * 120000 < first < 120000
    # damping of the last full cycle, against the purely elastic unloading of HS
    def damping(r):
        j = np.searchsorted(r["cyc"], [2.25, 3.25])
        a, b = j[0], min(j[1], len(r["cyc"]) - 1)
        return abs(np.trapezoid(r["tau"][a:b + 1], r["gamma"][a:b + 1])) / (2 * np.pi * r["tau"].max() * r["gamma"].max())
    assert damping(o) > 0.03
    assert damping(go("hs", s, c=0.1, OCR=20.0)) < 0.01


# --- NorSand ---------------------------------------------------------------------
def test_norsand_dense_and_loose():
    d = go("norsand", Setup("txcd", strain=39.0), psi0=-0.1)
    assert d["eta"].max() > 1.35 and d["eta"][-1] < d["eta"].max() - 0.05
    assert d["ev"][-1] < -1
    q = go("norsand", Setup("txcu"), psi0=0.06)["q"]
    assert q[-1] < 0.5 * q.max()  # static liquefaction


# --- SANISAND --------------------------------------------------------------------
def test_dm04_reaches_its_critical_state_undrained():
    o = go("dm04", Setup("txcu", strain=39.0), e0=0.85)
    pc = 101.3 * ((0.934 - 0.85) / 0.019) ** (1 / 0.7)
    assert o["p"][-1] == pytest.approx(pc, rel=0.03)
    assert o["eta"][-1] == pytest.approx(1.25, rel=0.02)


def test_dm04_step_size_independent_in_simple_shear():
    a, b = (go("dm04", Setup("dssu", fine=f)) for f in (0.5, 2.0))
    assert a["tau"][-1] == pytest.approx(b["tau"][-1], rel=0.01)


@pytest.mark.parametrize("csr,lo,hi", [(0.19, 3, 5.5), (0.15, 8, 13)])
def test_msf_cycles_to_liquefaction(csr, lo, hi):
    """Yang et al. (2022) Figs 8-9: about 4 and 11 cycles to r_u = 0.95."""
    o = go("msf", Setup("dssu", mode="cyc_stress", amp=100 * csr, cycles=16, fine=0.5))
    ru = 1 - o["p"] / 100
    assert lo <= o["cyc"][np.argmax(ru >= 0.95)] <= hi


def test_msf_strain_keeps_growing_but_dm04_locks():
    s = dict(mode="cyc_stress", amp=19, cycles=10, fine=0.5, strain_limit=30)
    grow = {}
    for k in ("dm04", "msf"):
        o = go(k, Setup("dssu", **s))
        last = [np.abs(o["gamma"][(o["cyc"] > c) & (o["cyc"] <= c + 1)]).max() for c in (7, 9)]
        grow[k] = last[1] - last[0]
    assert abs(grow["dm04"]) < 0.05 and grow["msf"] > 0.5


# --- PM4 -------------------------------------------------------------------------
SILT = {0.25: dict(Go=500, hpo=20), 0.50: dict(Go=660, hpo=50), 0.75: dict(Go=780, hpo=80)}
SILT_K0 = {0.25: 0.5, 0.50: 0.75, 0.75: 1.0}


@pytest.mark.parametrize("su,nbw,peak", [(0.25, 0.8, 0.268), (0.25, 0.5, 0.307), (0.25, 0.2, 0.352), (0.50, 0.8, 0.50), (0.75, 0.8, 0.75)])
def test_pm4silt_undrained_strength(su, nbw, peak):
    """Version 2.1 manual, Figs. 4.2 and 4.3: peak, then the input strength."""
    o = go("pm4silt", Setup("dssu", K0=SILT_K0[su], strain=20, fine=0.5), su=su, nbw=nbw, **SILT[su])
    assert o["tau"].max() / 100 == pytest.approx(peak, rel=0.02)
    assert o["tau"][-1] / 100 == pytest.approx(su, rel=0.02)


@pytest.mark.parametrize("su,mid,end,ev", [(0.25, 0.35, 0.39, 1.22), (0.50, 0.505, 0.505, 0.02), (0.75, 0.57, 0.55, -0.75)])
def test_pm4silt_drained(su, mid, end, ev):
    """Fig. 4.14: strength at 10 and 20% strain and volume change, with the
    vertical stress really held constant."""
    o = go("pm4silt", Setup("dssd", K0=SILT_K0[su], strain=20, fine=0.5), su=su, **SILT[su])
    assert np.interp(10, o["gamma"], o["tau"]) / 100 == pytest.approx(mid, rel=0.04)
    assert o["tau"][-1] / 100 == pytest.approx(end, rel=0.04)
    assert o["ev"][-1] == pytest.approx(ev, abs=0.12)
    assert o["sv"].min() > 98


@pytest.mark.parametrize("su,csr,target,tol", [(0.25, 0.20, 13, 0.15), (0.25, 0.157, 40, 0.15), (0.50, 0.35, 12, 0.2), (0.50, 0.275, 48, 0.2), (0.75, 0.4725, 13, 0.35)])
def test_pm4silt_cyclic_strength(su, csr, target, tol):
    """Fig. 4.8, 1 atm. The strong silt is on the weak side."""
    o = go("pm4silt", Setup("dssu", K0=SILT_K0[su], mode="cyc_stress", amp=100 * csr, cycles=80, strain_limit=4, fine=0.5), su=su, **SILT[su])
    assert cycles_to(o) == pytest.approx(target, rel=tol)


@pytest.mark.parametrize("CGC,ev", [(1.0, 0.47), (2.0, 0.70), (4.0, 1.01)])
def test_pm4silt_reconsolidation(CGC, ev):
    """Fig. 4.16: settlement after cycles to 3% strain at CSR = 0.20."""
    r = run(MODELS["pm4silt"](CGC=CGC, **SILT[0.25]), Setup("dssu", K0=0.5, mode="cyc_recon", amp=20, cycles=40, strain_limit=3, fine=0.5))
    assert not r.message and abs(r.out["gamma"][-1]) < 1e-3
    assert r.out["sv"][-1] == pytest.approx(100, abs=0.1)
    assert r.out["ev"][-1] == pytest.approx(ev, rel=0.3)


@pytest.mark.parametrize("Fsu", [0.8, 0.5, 0.2])
def test_pm4silt_strength_loss(Fsu):
    """Fig. 4.4: s_u until halfway, F_su times s_u in the end."""
    o = go("pm4silt", Setup("dssu", K0=0.5, strain=20, fine=0.5), Fsu=Fsu)
    assert np.interp(9.9, o["gamma"], o["tau"]) == pytest.approx(25, rel=0.02)
    assert o["tau"][-1] == pytest.approx(25 * Fsu, abs=1.0)


@pytest.mark.parametrize("Dr,hpo,csr", [(0.35, 0.52, 0.090), (0.55, 0.40, 0.147), (0.75, 0.62, 0.312)])
def test_pm4sand_cyclic_strength(Dr, hpo, csr):
    """Manual target: 3% strain in 15 cycles at K0 = 0.5."""
    o = go("pm4sand", Setup("dssu", K0=0.5, mode="cyc_stress", amp=100 * csr, cycles=40, strain_limit=4, fine=0.5), Dr=Dr, hpo=hpo)
    assert cycles_to(o) == pytest.approx(15, rel=0.2)
    assert o["ru"].max() > 0.95


def test_pm4sand_K0_effect():
    """Manual Fig. 4.11: about 27 cycles at K0 = 0.8 for Dr = 55%."""
    o = go("pm4sand", Setup("dssu", K0=0.8, mode="cyc_stress", amp=14.7, cycles=40, strain_limit=4, fine=0.5), Dr=0.55, hpo=0.40)
    assert cycles_to(o) == pytest.approx(27, rel=0.15)


def test_pm4sand_step_size():
    """Halving the step must not change the cycle count much."""
    n = [cycles_to(go("pm4sand", Setup("dssu", K0=0.5, mode="cyc_stress", amp=9.0, cycles=30, strain_limit=4, fine=f), Dr=0.35, hpo=0.52)) for f in (0.5, 1.0)]
    assert n[0] == pytest.approx(n[1], rel=0.08)


@pytest.mark.parametrize("test,sv,peak,ev", [("dssd", 100, 0.77, -1.65), ("dssd", 25, 0.84, None), ("psd", 100, 5.0, -2.85), ("psd", 25, 5.5, None)])
def test_pm4sand_drained(test, sv, peak, ev):
    """Version 3.3 manual, Dr = 75%: peak strength and volume change (%) at 10%."""
    o = go("pm4sand", Setup(test, K0=0.5 if test == "dssd" else 1.0, sv0=sv, strain=10, fine=0.5), Dr=0.75, hpo=0.62)
    ratio = o["tau"] / o["sv"] if test == "dssd" else o["sv"] / o["sh"]
    assert ratio.max() == pytest.approx(peak, rel=0.03)
    if ev:
        assert o["ev"][-1] == pytest.approx(ev, abs=0.5)


# PM4Sand3D manual, 1 atm: peak friction angle in triaxial compression and plane
# strain, and peak stress ratio in simple shear
HPO3 = {0.35: 0.22, 0.55: 0.20, 0.75: 0.15}


@pytest.mark.parametrize("Dr,txc,psc,dss", [(0.35, 32.8, 35.8, 0.58), (0.55, 35.5, 38.5, 0.655), (0.75, 38.6, 41.7, 0.74)])
def test_pm4sand3d_drained_strength(Dr, txc, psc, dss):
    for test, phi in (("txcd", txc), ("psd", psc)):
        o = go("pm4sand3d", Setup(test, sv0=101.3, strain=10, fine=0.5), Dr=Dr, hpo=HPO3[Dr])
        k = (o["sv"] / o["sh"]).max()
        assert np.degrees(np.arcsin((k - 1) / (k + 1))) == pytest.approx(phi, abs=0.7)
    ends = []
    for fine in (0.5, 1.0):
        o = go("pm4sand3d", Setup("dssd", K0=0.5, sv0=101.3, strain=10, fine=fine), Dr=Dr, hpo=HPO3[Dr])
        assert (o["tau"] / o["sv"]).max() == pytest.approx(dss, rel=0.06)
        ends.append(o["tau"][-1])
    assert ends[0] == pytest.approx(ends[1], rel=0.01)  # no dependence on step size


@pytest.mark.parametrize("Dr,csr,target", [(0.35, 0.19, 10), (0.55, 0.33, 5), (0.75, 0.45, 8)])
def test_pm4sand3d_cyclic_triaxial(Dr, csr, target):
    """Manual Fig. 4.20 is followed to within a factor of about 1.6, with strain
    growing over several cycles and leaning towards extension."""
    r = run(MODELS["pm4sand3d"](Dr=Dr, hpo=HPO3[Dr]), Setup("txcu", mode="cyc_stress", amp=200 * csr, cycles=20, strain_limit=6, fine=0.5))
    ea = r.out["ea"]
    n1, n3 = (r.cyc[np.argmax(np.abs(ea) >= x)] for x in (1, 3))
    assert target / 1.6 < n3 < target * 1.6
    assert ea.min() < -5.9 and n3 > n1
    for st in r.states[::50]:  # the back-stress stays deviatoric
        assert abs(st.k["a"][:3].sum()) < 1e-9


@pytest.mark.parametrize("Dr,csr", [(0.35, 0.090), (0.55, 0.147)])
def test_pm4sand3d_cyclic_simple_shear(Dr, csr):
    """Manual target: 3% strain in 15 cycles."""
    o = go("pm4sand3d", Setup("dssu", K0=0.5, mode="cyc_stress", amp=100 * csr, cycles=40, strain_limit=4, fine=0.5), Dr=Dr, hpo=HPO3[Dr])
    assert cycles_to(o) == pytest.approx(15, rel=0.4)


def test_pm4silt_drained_shear_keeps_flowing():
    """The stress return used to lock up near the bounding surface."""
    r = run(MODELS["pm4silt"](), Setup("dssd", K0=0.5, strain=10, fine=0.5))
    assert r.plastic[5:].mean() > 0.98 and r.sig[-1, 1] == pytest.approx(100, abs=0.5)


@pytest.mark.parametrize("test", ["txcd", "psd", "tt"])
def test_msf_unload_reload_completes(test):
    """The axial strain passes a turning point on unloading, which used to send
    the test off to 40% extension."""
    r = run(MODELS["msf"](), Setup(test, mode="loop", strain=5, fine=0.5))
    assert not r.message and r.plastic.mean() > 0.9
    assert r.out["ea"][-1] == pytest.approx(5.0, abs=0.01) and r.out["ea"].min() > -0.5


# --- every model in every test ------------------------------------------------------
@pytest.mark.parametrize("key", MODELS)
@pytest.mark.parametrize("test", TESTS)
def test_everything_runs(key, test):
    M = MODELS[key]
    if M.plane_strain_only and not TESTS[test].get("ps"):
        with pytest.raises(ValueError):
            go(key, Setup(test))
        return
    modes = ["mono", "loop"] if TESTS[test]["kind"] == "comp" else ["mono", "extension", "loop", "cyc_stress"]
    for mode in modes:
        r = run(M(), Setup(test, mode=mode, strain=5, amp=12, cycles=2, fine=0.5))
        assert np.isfinite(r.sig).all() and "undefined" not in r.message
        if TESTS[test].get("undrained"):
            assert np.abs(r.out["ev"]).max() < 0.01
        for st in (r.states[0], r.states[-1]):
            for s in r.model.surfaces(st, 300.0):
                assert np.isfinite(s["Q"]).all() and np.isfinite(s["g"]).all()

@pytest.mark.parametrize("key", MODELS)
def test_reconsolidation_completes(key):
    r = run(MODELS[key](), Setup("dssu", K0=0.5, mode="cyc_recon", amp=12, cycles=3, fine=0.5))
    assert not r.message and r.out["ev"][-1] > -1e-3
    assert r.out["sv"][-1] == pytest.approx(100, abs=0.1)


# --- hypoplasticity ------------------------------------------------------------
NUMGEO = {  # constants of the check curves in numgeo-hypo-igs-isa-gis
    "igs": {}, "gis": {},
    "isa": dict(ei0=1.15, mR=3.6, R=1.0, b0=0.1, bmax=0.1, chi0=1.5, chimax=1.5, Ca=0.02, cz=300.0)}


def follow(key, targets, n=300):
    """Stress after a prescribed strain path from 100 kPa and e = 0.80."""
    m = MODELS[key](phic=np.degrees(0.577), **NUMGEO[key])
    m.deta = 1e9
    st = m.start(np.array([100.0, 100.0, 100.0, 0.0]))
    a = np.zeros(4)
    for b in targets:
        b = np.asarray(b, float)
        for i in range(1, n + 1):
            goal = a + (b - a) * i / n
            for _ in range(200):
                m.hypo_step(st, np.zeros((4, 4)), np.eye(4), np.zeros(4), goal - st.eps, None, None)
                if np.abs(goal - st.eps).max() < 1e-10:
                    break
        a = b
    return st.sig


OED = [(0, x, 0, 0) for x in (0.0103, 0.0082, 0.0163)]
TCU = [(-x, 2 * x, -x, 0) for x in (0.005, 0.0025, 0.015)]


@pytest.mark.parametrize("key,path,sh,sv,tol", [("igs", OED, 715.6, 1577.4, 0.006), ("gis", OED, 648.8, 1392.9, 0.006), ("isa", OED, 421.0, 876.8, 0.02),
                                                ("igs", TCU, 48.4, 189.0, 0.006), ("gis", TCU, 41.5, 162.5, 0.006), ("isa", TCU, 26.7, 105.3, 0.02)])
def test_hypoplastic_check_curves(key, path, sh, sv, tol):
    """End points of the element tests published with numgeo."""
    s = follow(key, path)
    assert s[0] == pytest.approx(sh, rel=tol) and s[1] == pytest.approx(sv, rel=tol)


def test_hypoplastic_limits():
    """Critical state is a stationary point; the loosest soil stays on the
    Bauer curve in isotropic compression."""
    m = MODELS["hypo"]()
    st = m.start(np.array([100.0, 100.0, 100.0, 0.0]))
    q = m.Mc * 100
    st.sig = np.array([100 - q / 3, 100 + 2 * q / 3, 100 - q / 3, 0.0])
    st.e = float(m.csl(100.0))
    B = m.base(st)
    d = np.linalg.solve(B["L"], B["N"])
    assert np.linalg.norm(d) == pytest.approx(1, abs=1e-6) and d[:3].sum() == pytest.approx(0, abs=1e-6)
    assert m.limit_ratio(1.0)[0] == pytest.approx(1, abs=1e-4)
    ei = lambda p: 1.15 * np.exp(-((3 * p / 4e6) ** 0.27))  # noqa: E731
    r = run(MODELS["hypo"](e0=ei(100.0)), Setup("iso", smax=800))
    assert r.e[-1] == pytest.approx(ei(r.out["p"][-1]), abs=1e-3)


@pytest.mark.parametrize("key", ["hypo", "igs", "isa", "gis"])
def test_hypoplastic_critical_state(key):
    """Dense and loose sand move towards the same state. Dense sand is slow:
    at 39% strain about a third of its state parameter is still left."""
    dense, loose = (go(key, Setup("txcd", strain=39), e0=e) for e in (0.70, 1.00))
    M = MODELS[key]().Mc
    assert loose["eta"][-1] == pytest.approx(M, rel=0.02)
    assert M < dense["eta"][-1] < M + 0.4 * (dense["eta"].max() - M)
    for o in (dense, loose):
        assert abs(o["psi"][-1]) < 0.5 * abs(o["psi"][0])
        assert np.abs(o["sh"] - 100).max() < 0.05


def test_intergranular_strain_stops_ratcheting():
    s = Setup("dssd", K0=0.5, mode="cyc_stress", amp=10, cycles=10, fine=0.5)
    basic, igs = go("hypo", s)["ev"][-1], go("igs", s)["ev"][-1]
    assert basic > 1 and igs < 0.1


def test_overshooting():
    s = Setup("txcu", mode="loop", strain=4)
    basic, igs, gis = (go(k, s)["eta"].max() for k in ("hypo", "igs", "gis"))
    assert igs > 1.08 * basic and gis < 1.02 * basic


# --- faults found in the audit before publication ------------------------------------
@pytest.mark.parametrize("key", ["mcc", "hs", "hss", "hypo", "igs", "isa", "gis"])
@pytest.mark.parametrize("K0", [0.4, 0.5, 0.6])
def test_isotropic_compression_compresses_at_low_K0(key, K0):
    """Driven by axial strain, the test used to follow shear failure and lose p'."""
    o = go(key, Setup("iso", K0=K0, smax=800))
    assert o["p"][-1] == pytest.approx(800, rel=2e-3)
    assert np.diff(o["p"]).min() > -1e-2
    assert o["qabs"][-1] == pytest.approx(o["qabs"][0], abs=0.5)


@pytest.mark.parametrize("test,K0,amp", [("psd", 0.5, 0.5), ("psd", 1.0, 1.0), ("tt", 0.5, 0.5), ("tt", 0.7, 0.5)])
def test_msf_strain_cycles_stay_bounded(test, K0, amp):
    """The tangent can become singular on unloading; one step used to run away."""
    o = go("msf", Setup(test, mode="cyc_strain", amp=amp, K0=K0, cycles=5, fine=0.5))
    assert np.isfinite(o["q"]).all() and o["cyc"][-1] == pytest.approx(5.25, abs=0.01)
    assert o["qabs"].max() < 3.0 * o["p"].max()
    assert np.abs(o["ev"]).max() < 10


def test_msf_unload_reload_has_no_stress_spike():
    r = run(MODELS["msf"](), Setup("psd", mode="loop", K0=0.5))
    assert r.message == "" and r.out["ea"][-1] == pytest.approx(10, abs=0.01)
    assert np.abs(np.diff(r.out["qx"])).max() < 5  # kPa per step
    assert np.sign(r.out["q"][np.abs(r.out["qx"]) > 1]) == pytest.approx(np.sign(r.out["qx"][np.abs(r.out["qx"]) > 1]))
