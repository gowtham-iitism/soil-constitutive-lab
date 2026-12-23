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
| Earthquake engineering | PM4Sand (version 3.1 form), PM4Silt (version 1) |

## Tests

Triaxial, plane strain and direct simple shear (each drained or undrained), true triaxial at constant p′ and b, isotropic compression and oedometer. Loading can be monotonic, reversed, load–unload–reload, or cyclic under stress or strain control.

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

Run the checks with `pip install pytest` and `python -m pytest -q`. They compare the models with closed-form strengths, the exact undrained Cam Clay solution, Hardening Soil reference moduli, published SANISAND-MSf cycle counts and the cyclic strengths in the PM4Sand and PM4Silt manuals.

Known gaps:

* **PM4Sand** follows the manual's cyclic strengths closely: 3% strain in about 15, 15 and 13 to 14 cycles at D_R = 35, 55 and 75%, against a target of 15 (K₀ = 0.5). The version 3.1 changes and the C_DR rule were taken from the open-source OpenSees model, not from the version 3.1 manual, which was not available.
* **PM4Silt** matches the manual at sᵤ/σ′vc = 0.25. At 0.50 it needs about 65 to 85% of the manual's cycles and at 0.75 about 40 to 75%, so it is on the weak side for strong silts. The equations agree with the OpenSees model and the step size is not the cause; the reason is not known. φ′max = 60° also comes from OpenSees, since the manual gives no value.
* **HS-Small** uses a scalar strain history in place of Benz's tensor, and its small-strain hardening factor is written from memory and has not been checked against Benz's thesis.
* **Hardening Soil:** E₅₀ is matched from OCR = 2 upwards. With OCR = 1 the cap yields too and adds strain, so the measured E₅₀ is about 12% lower. This follows from the model's equations and has been left as it is.
* PM4Sand and PM4Silt are plane strain only, so triaxial tests are not offered for them.

These are single-element teaching implementations of published equations, not the authors' own codes. **Do not use them for design.**

## Licence

MIT. See `LICENSE`.