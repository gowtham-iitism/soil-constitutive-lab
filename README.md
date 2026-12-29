# Soil model lab

An interactive teaching tool for constitutive modelling of soils. Pick a model and a laboratory test, and watch the stress point move through stress, strain and state space while the yield, bounding, dilatancy and critical state surfaces move with it.

**[Open the live app](https://soil-constitutive-models-iitism.streamlit.app/)** in your browser. There is nothing to install. If it is asleep, wake it with the button on the page.

## Run it on your own computer

**Windows:** double-click `start_windows.bat`.

**Any system** (Python 3.11 or newer):

```
pip install -r requirements.txt
streamlit run app.py
```

## Models

| Group | Models |
|---|---|
| Failure criteria | Tresca, Mohr–Coulomb, Drucker–Prager, Matsuoka–Nakai, Lade–Duncan |
| Critical state | Modified Cam Clay, NorSand |
| Double hardening | Hardening Soil, HS-Small |
| Bounding surface | SANISAND (Dafalias & Manzari 2004), SANISAND-MSf (Yang, Taiebat & Dafalias 2022) |
| Hypoplasticity | Basic model (von Wolffersdorff 1996), and with intergranular strain: IGS (Niemunis & Herle 1997), ISA (Fuentes et al. 2020), GIS (Mugele et al. 2024) |
| Earthquake engineering | PM4Sand (version 3.3, plane strain), PM4Sand3D (version 1, also triaxial), PM4Silt (version 2.1, plane strain) |

## Tests

Triaxial, plane strain and direct simple shear (each drained or undrained), true triaxial at constant p′ and b, isotropic compression and oedometer. Loading can be monotonic, reversed, load–unload–reload, or cyclic under stress or strain control. In undrained simple shear, a cyclic test can be followed by reconsolidation.

## In class

* Start from the ready-made demonstrations in the sidebar. Each says what to look for.
* Compare up to three models, or one model with three parameter sets, under the same test.
* Every panel has a menu, so any view can go in any position: 3D principal stress space, p′–q, π-plane, stress-ratio plane, stress–strain, e–ln p′, state parameter, stiffness decay and each model's internal variables.
* Dots under the slider mark events such as first yield, peak, phase transformation and initial liquefaction.
* Drag the 3D view to rotate it. Hold Shift or Ctrl and scroll to zoom any panel; double-click to reset.
* "Download this animation" saves one HTML file that plays offline in any browser.

## Conventions

Compression is positive, stresses are effective and in kPa, y is vertical. θ = 0° is triaxial compression and 60° is extension. q is negative in extension.

## How far to trust it

Use it to learn and teach how the models behave. **Do not use it for design.** Each model is a single-element implementation written from the published equations, not the authors' own code.

### What has been checked

| Models | Compared with | Agreement |
|---|---|---|
| Tresca, Mohr–Coulomb, Drucker–Prager, Matsuoka–Nakai, Lade–Duncan | Exact strengths | Within 0.5% |
| Modified Cam Clay, NorSand, SANISAND, basic hypoplasticity | Separately written solutions of the same equations, in monotonic triaxial tests | Mostly within 0.5% |
| SANISAND | A separately written solution for undrained cyclic simple shear | p′ within 1%, shear strain within about 3% |
| SANISAND-MSf | Cycles to initial liquefaction in Yang et al. (2022), cyclic simple shear | 4.0 and 10.5 cycles, against about 4 and 11 |
| Hypoplasticity with IGS, GIS and ISA | [Curves published with numgeo](https://github.com/j-machacek/numgeo-hypo-igs-isa-gis), same strain paths | Stresses within about 0.5% (IGS, GIS) and 1.5% (ISA) |
| Hardening Soil | Its own inputs E₅₀, E_oed and K₀ⁿᶜ, for eight soils in Benz (2007) | Within about 3% |
| HS-Small | Stiffness decay curve, dense Hostun sand in Benz (2007) | Within about 16% up to 0.13% shear strain |
| PM4Sand | Version 3.3 manual | Drained peak strength within about 3%; 13 to 14 cycles to 3% strain, against 15 |
| PM4Sand3D | Version 1 manual | Drained peak strength within about 5%; cyclic tests only approximate |
| PM4Silt | Version 2.1 manual | Strengths within a few percent; cycles to 3% strain mostly within about 15% |

To run the automated checks yourself: `pip install pytest`, then `python -m pytest -q`.

### Where to be careful

**Cyclic tests.** Read cycle counts as approximate, above all for these models:

* **PM4Sand3D, cyclic triaxial:** about 9, 11 and 16 cycles to 3% strain at D_R = 35, 55 and 75%, against 10, 7 and 12 in the manual (middle stress ratios). At low stress ratios, loose sand fails in about half the manual's cycles and dense sand may not fail at all.
* **PM4Sand3D, cyclic simple shear:** about 20, 18 and 9 cycles, against 15. For dense sand, h_po = 0.40 in place of the manual's 0.15 brings it back to 15.
* **PM4Silt:** about 30% too few cycles for strong silt (sᵤ/σ′vc = 0.75) without static shear. The reason is not known. Settlement after shaking is within about 20% at C_GC = 2 and up to about 25% too large at C_GC = 4.
* **ISA:** with a large β_h,max, the number of cycles is sensitive to the starting intergranular strain.
* **SANISAND-MSf:** in strain-controlled true triaxial cycles starting from K₀ below 1, the volume change depends on the step size.

**Stiffness.**

* **HS-Small:** the measured E₅₀ is about 4 to 12% above the input. For loose sand, the shear modulus falls up to a third below the reference curve near 0.03% strain.
* **Hardening Soil:** the internal stiffness E_i is within 8% of Benz's value for six of the eight soils. For the two most cohesive it is 13% and 66% higher; the reason is not known. Some sets of inputs cannot all be met, and the app then shows a warning.

**What is left out.**

* PM4Sand and PM4Silt work in plane strain only, as in their manuals. For triaxial tests on sand, use PM4Sand3D.
* Only PM4Silt softens after shaking, so the other models settle less in the reconsolidation test.
* HS-Small has only the Mohr–Coulomb failure criterion.
* The hypoplastic models leave out numgeo's optional correction for stresses that overshoot.

### Choices where the source is unclear

* **PM4Sand3D flow rule:** the sign of factors B and C, as printed, disagrees with the manual's own Lode function. The printed sign is used because only it reproduces the manual's figures. It makes no difference in triaxial tests.
* **PM4Sand3D loading history:** the manual does not say how the starting point of loading changes when a back-stress component passes through zero. The rule used is the one that best follows its cyclic figures.
* **PM4Silt:** the manual gives no φ′max, so 60° is taken from OpenSees. With F_su, the strength drops to the right level but at a smaller strain than in the manual.
* **Hypoplasticity:** the Lode-angle factor F follows numgeo, not von Wolffersdorff's original expression.

### Sources

PM4Sand: Boulanger & Ziotopoulou (2023). PM4Sand3D: Kippen, Boulanger & Ziotopoulou (2026). PM4Silt: Boulanger & Ziotopoulou (2023, revised 2024). Hardening Soil and HS-Small: Benz (2007). Hypoplastic check curves: Machaček, Tafili & Grandas-Tavera (2026); none of their GPL code is used here. The Theory tab in the app lists the references for every model.

Found a mistake? Please [open an issue](https://github.com/gowtham-iitism/soil-constitutive-lab/issues).

## Licence

MIT. See `LICENSE`.