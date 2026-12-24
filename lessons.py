"""Ready-made classroom demonstrations.

runs: list of (label, model key, parameter overrides); setup: Setup fields.
"""

LESSONS = [
    dict(title="Failure criteria: compression against extension", look="Watch the π-plane. Drucker–Prager is matched to Mohr–Coulomb in compression, so in extension it lets the stress point go well past the Mohr–Coulomb hexagon. Matsuoka–Nakai stays on the corner.",
         runs=[("Mohr–Coulomb", "mc", dict(c=0.0)), ("Drucker–Prager", "dp", dict(c=0.0)), ("Matsuoka–Nakai", "mn", dict(phi=30.0))], setup=dict(test="txcd", mode="extension", strain=5.0)),
    dict(title="Lode angle: Matsuoka–Nakai against Lade–Duncan", look="Constant p′, b = 0.5. Both criteria agree in triaxial compression; Lade–Duncan gives the higher strength as b increases. Change b and run again.",
         runs=[("Mohr–Coulomb", "mc", dict(phi=33.0, c=0.0)), ("Matsuoka–Nakai", "mn", {}), ("Lade–Duncan", "ld", {})], setup=dict(test="tt", b=0.5, strain=6.0)),
    dict(title="Cam Clay: normally consolidated against overconsolidated", look="Same drained test, OCR 1 and OCR 8. The wet-side clay contracts and hardens; the dry-side clay peaks on the initial ellipse, dilates and softens to the critical state line.",
         runs=[("OCR = 1", "mcc", {}), ("OCR = 8", "mcc", dict(OCR=8.0))], setup=dict(test="txcd", strain=30.0)),
    dict(title="Cam Clay: undrained effective stress paths", look="With volume locked, the wet-side path moves left to critical state and the dry-side path moves right. Both finish on the same CSL in e–ln p′.",
         runs=[("OCR = 1", "mcc", {}), ("OCR = 2.5", "mcc", dict(OCR=2.5)), ("OCR = 8", "mcc", dict(OCR=8.0))], setup=dict(test="txcu", strain=15.0)),
    dict(title="Hardening Soil: loading, unloading and reloading", look="Drained triaxial with one unload–reload loop. The shear surface opens up towards failure and does not shrink on unloading; the loop shows the stiffer E_ur.",
         runs=[("Hardening Soil", "hs", {})], setup=dict(test="txcd", mode="loop", strain=6.0)),
    dict(title="Small-strain stiffness: HS against HS-Small", look="Cycles of 0.02% shear strain. After the first cycle HS is elastic with one constant slope; HS-Small is stiffer and keeps forming hysteresis loops. Open the view 'Elastic shear modulus G' to see it reset at each reversal.",
         runs=[("HS", "hs", dict(OCR=20.0)), ("HS-Small", "hss", dict(OCR=20.0))], setup=dict(test="dssd", mode="cyc_strain", amp=0.02, cycles=3)),
    dict(title="NorSand: dense against loose sand, drained", look="State parameter −0.10 against +0.05. Dense sand dilates, peaks and softens; loose sand contracts and hardens. ψ goes to zero for both.",
         runs=[("Dense, ψ₀ = −0.10", "norsand", dict(psi0=-0.10)), ("Loose, ψ₀ = +0.05", "norsand", dict(psi0=0.05))], setup=dict(test="txcd", strain=25.0)),
    dict(title="NorSand: static liquefaction", look="Undrained loose sand peaks at a small strain and then loses most of its strength as p′ falls.",
         runs=[("Loose, ψ₀ = +0.06", "norsand", dict(psi0=0.06)), ("Dense, ψ₀ = −0.05", "norsand", dict(psi0=-0.05))], setup=dict(test="txcu", strain=8.0)),
    dict(title="SANISAND: critical state from any density", look="Three void ratios, same drained test. The bounding and dilatancy surfaces move with ψ and merge with the critical surface at the end.",
         runs=[("Dense, e₀ = 0.70", "dm04", dict(e0=0.70)), ("Medium, e₀ = 0.80", "dm04", {}), ("Loose, e₀ = 0.90", "dm04", dict(e0=0.90))], setup=dict(test="txcd", strain=30.0)),
    dict(title="Cyclic mobility: basic against advanced SANISAND", look="Undrained cyclic simple shear. After liquefaction the DM04 loops lock at about 1% strain; in SANISAND-MSf strain keeps growing. The two sands have different calibrations, so compare the pattern and not the cycle counts.",
         runs=[("DM04", "dm04", {}), ("SANISAND-MSf", "msf", {})], setup=dict(test="dssu", mode="cyc_stress", amp=19.0, cycles=8, strain_limit=10.0)),
    dict(title="PM4Sand: loose against dense at one CSR", look="Same cyclic stress ratio, Dr 35% and 75%. Watch the back-stress cone, the pore pressure ratio and the strain per cycle.",
         runs=[("Dr = 35%", "pm4sand", dict(Dr=0.35, hpo=0.52)), ("Dr = 75%", "pm4sand", dict(Dr=0.75, hpo=0.62))], setup=dict(test="dssu", mode="cyc_stress", K0=0.5, amp=15.0, cycles=15, strain_limit=6.0)),
    dict(title="PM4Sand3D: cyclic triaxial test", look="Equal stress cycles in compression and extension. The surfaces are closer in extension (π-plane), so once p′ is low the strain drifts to the extension side, even though the loading is symmetric.",
         runs=[("Dr = 55%", "pm4sand3d", dict(Dr=0.55, hpo=0.20))], setup=dict(test="txcu", mode="cyc_stress", K0=1.0, amp=66.0, cycles=9, strain_limit=6.0)),
    dict(title="Settlement after shaking: PM4Silt", look="Cycles raise the pore pressure, the shear strain returns to zero, and the water then drains. The larger C_GC is, the more the silt settles. Watch the σ′ᵥ–εᵥ panel at the end.",
         runs=[("C_GC = 1", "pm4silt", {"CGC": 1.0}), ("C_GC = 2", "pm4silt", {"CGC": 2.0}), ("C_GC = 4", "pm4silt", {"CGC": 4.0})], setup=dict(test="dssu", mode="cyc_recon", K0=0.5, amp=20.0, cycles=30, strain_limit=5.0)),
    dict(title="Sand-like against clay-like cyclic behaviour", look="PM4Sand reaches a pore pressure ratio near 1 and banana-shaped loops. PM4Silt stops at a residual effective stress and keeps rounder loops.",
         runs=[("PM4Sand", "pm4sand", {}), ("PM4Silt", "pm4silt", {})], setup=dict(test="dssu", mode="cyc_stress", K0=0.5, amp=19.0, cycles=25, strain_limit=5.0)),
]
