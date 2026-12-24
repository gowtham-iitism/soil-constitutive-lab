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

Run the checks with `pip install pytest` and `python -m pytest -q`. They compare the models with closed-form strengths, the exact undrained Cam Clay solution, Hardening Soil reference moduli, published SANISAND-MSf cycle counts the cyclic and drained strengths in the PM4Sand, PM4Sand3D and PM4Silt manuals, and the hypoplastic check curves published with numgeo.

Known gaps:

* **PM4Sand** follows the version 3.3 manual (Boulanger & Ziotopoulou 2023). It reaches 3% strain in about 14, 14 and 13 cycles at D_R = 35, 55 and 75%, against a target of 15 (K₀ = 0.5). Drained peak strengths agree within about 3%.
* **PM4Sand3D** follows the version 1 manual (Kippen, Boulanger & Ziotopoulou 2026). Drained peak strengths in triaxial, plane strain and simple shear tests agree within about 5%. Cyclic behaviour is only approximate:
  * Cyclic triaxial tests take about 9, 11 and 16 cycles to 3% strain at the middle stress ratios (D_R = 35, 55 and 75%), against 10, 7 and 12. At low stress ratios loose sand fails in about half the manual's cycles, and dense sand may not fail at all.
  * Cyclic simple shear takes about 20 and 18 cycles at D_R = 35 and 55%, against 15. At 75% it takes only 9; h_po = 0.40 in place of the manual's 0.15 brings it back to 15.
  * The manual does not say how the starting point of loading changes when a back-stress component passes through zero. The rule used was chosen because it follows the manual's cyclic figures.
  * The factors B and C of the flow rule are printed with a sign that does not agree with the manual's own Lode function. The printed sign is used, because only it reproduces the manual's figures. It makes no difference in triaxial tests.
* **PM4Silt** follows the version 2.1 manual (Boulanger & Ziotopoulou 2023, revised 2024), including the post-shaking strength factor and reconsolidation. Undrained and drained strengths agree within a few percent.
  * With the manual's inputs it mostly takes within about 15% of the manual's cycles to 3% strain at sᵤ/σ′vc = 0.25 and 0.50. At 0.75 without static shear it takes about 30% fewer; the reason is not known. That is a few percent in cyclic strength.
  * Settlement after shaking is within about 20% of the manual at the default C_GC = 2 and up to about 25% larger at C_GC = 4. With F_su the strength falls to the right level, but at a smaller strain than in the manual.
  * φ′max = 60° comes from OpenSees, since the manual gives no value.
* **Hypoplastic models** are written from the published equations and checked against the curves in [numgeo-hypo-igs-isa-gis](https://github.com/j-machacek/numgeo-hypo-igs-isa-gis) by J. Machaček and co-workers (Machaček, Tafili & Grandas-Tavera 2026). None of that repository's GPL code is used here. For the same strain path (oedometer, undrained triaxial and cyclic simple shear), stresses agree within about 0.5% for IGS and GIS and 1.5% for ISA.
  * The Lode-angle factor F follows the numgeo version, not von Wolffersdorff's original expression.
  * numgeo's optional projection of stresses that overshoot is not included.
  * ISA with a large β_h,max is sensitive to the starting intergranular strain, so its cycle counts are approximate.
* **HS-Small** follows Benz's thesis (2007): the tensorial strain history, the doubled threshold strain, the hardening factor and the contraction rule. In drained triaxial tests on his dense Hostun sand the secant shear modulus stays within about 16% of the Santos & Correia curve up to a shear strain of 0.13%. On his loose sand it falls up to about a third below the curve near 0.03%. The measured E₅₀ is about 4 to 12% above the input, because the internal parameters are found without the small-strain stiffness. Only the Mohr–Coulomb version is included.
* **Hardening Soil:** the internal parameters are solved for so that normally consolidated soil returns the input E₅₀, E_oed and K₀ⁿᶜ. For eight soils tabulated by Benz (2007), all three come back within about 3%. The internal stiffness E_i is within 8% of his value for six of them. For the two with the most cohesion it is higher, by 13% and 66%; the reason is not known. Some parameter sets cannot be met, and the app then shows a warning.
* PM4Sand and PM4Silt are plane strain only, as in their manuals. Only PM4Silt has the softer moduli after shaking, so the other models settle less in the reconsolidation test. For triaxial tests on sand, choose PM4Sand3D.

These are single-element teaching implementations of published equations, not the authors' own codes. **Do not use them for design.**

## Licence

MIT. See `LICENSE`.