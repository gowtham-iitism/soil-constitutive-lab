"""Soil constitutive model lab. Run with: streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from lessons import LESSONS
from player import QUANT, build
from soilmodels import MODELS, TESTS, Setup, run

st.set_page_config(page_title="Soil constitutive model lab", page_icon=":material/landslide:", layout="wide")
st.html("<style>.block-container{padding:2.6rem 2rem 2rem}</style>")

SLOTS = ("A", "B", "C")
S = st.session_state


# --- state helpers -----------------------------------------------------------
def pkey(slot, model, param):
    return f"par_{slot}_{model}_{param}"


def defaults():
    base = dict(n=1, test="txcd", sv0=100.0, K0=1.0, mode="mono", strain=10.0, smax=800.0, amp=20.0, bias=0.0, cycles=10, b=0.5, strain_limit=10.0, amp_e=0.5)
    for k, v in base.items():
        S[k] = S.get(k, v)  # writing it back keeps the value and the box in step while the input is hidden
    for slot, m in zip(SLOTS, ("mcc", "norsand", "dm04")):
        S.setdefault(f"model_{slot}", m)
        S.setdefault(f"name_{slot}", "")


def load_lesson():
    i = S.lesson
    if i is None:
        return
    les = LESSONS[i]
    for k in [k for k in S if str(k).startswith("par_")]:
        del S[k]
    base = dict(sv0=100.0, K0=1.0, mode="mono", strain=10.0, smax=800.0, amp=20.0, bias=0.0, cycles=10, b=0.5, strain_limit=10.0, amp_e=0.5)
    base.update(les["setup"])
    if base["mode"] == "cyc_strain":
        base["amp_e"], base["amp"] = base["amp"], 20.0
    for k, v in base.items():
        S[k] = v
    S.n = len(les["runs"])
    for slot, (label, key, par) in zip(SLOTS, les["runs"]):
        S[f"model_{slot}"], S[f"name_{slot}"] = key, label
        for k, v in par.items():
            S[pkey(slot, key, k)] = v


def clear_name(slot):
    S[f"name_{slot}"] = ""


def reset_params(slot):
    for k in [k for k in S if str(k).startswith(f"par_{slot}_")]:
        del S[k]


@st.cache_data(show_spinner=False, max_entries=24)
def simulate(specs, setup, title, dark):
    """specs: ((label, model key, ((param, value), ...)), ...)"""
    out = [run(MODELS[k](**dict(par)), Setup(**dict(setup))) for _, k, par in specs]
    labels = [s[0] for s in specs]
    frames = []
    for lab, r in zip(labels, out):
        cols = {QUANT[k]: r.out[k] for k in QUANT if k in r.out}
        cols.update({"σ′₁ (kPa)": r.out["s1"], "σ′₂ (kPa)": r.out["s2"], "σ′₃ (kPa)": r.out["s3"], **r.out["internals"]})
        d = pd.DataFrame(cols)
        frames.append(d.iloc[np.unique(np.linspace(0, len(d) - 1, min(len(d), 3000)).astype(int))].reset_index(drop=True))
    facts = [dict(q=float(np.abs(r.out["q"]).max()), tau=float(np.abs(r.out["tau"]).max()), eta=float(np.abs(r.out["eta"]).max()), msg=r.message, advice=r.model.advice) for r in out]
    return build(out, labels, title, dark), frames, facts


# --- sidebar -------------------------------------------------------------------
defaults()


def param_input(slot, m, q):
    k = pkey(slot, m.key, q.key)
    S.setdefault(k, q.default)
    if q.choices:
        return st.selectbox(q.label, q.choices, key=k, help=q.help or None)
    fmt = "%.0f" if q.step >= 1 else "%.4g"
    return st.number_input(q.label, float(q.lo), float(q.hi), step=float(q.step), format=fmt, key=k, help=q.help or None)


with st.sidebar:
    st.title("Soil model lab")
    st.selectbox("Ready-made demonstrations", range(len(LESSONS)), index=None, format_func=lambda i: LESSONS[i]["title"], key="lesson", on_change=load_lesson, placeholder="Choose one, or set up your own test")
    st.segmented_control("Models to compare", [1, 2, 3], key="n", required=True)

    st.subheader("Test")
    st.selectbox("Laboratory test", list(TESTS), format_func=lambda k: TESTS[k]["name"], key="test")
    T = TESTS[S.test]
    comp = T["kind"] == "comp"
    MODES = {"mono": "Load to the end", "loop": "Load, unload, reload"} if comp else {
        "mono": "Monotonic", "extension": "Monotonic, reversed" if T["kind"] == "dss" else "Extension", "loop": "Load, unload, reload", "cyc_stress": "Cyclic, stress controlled", "cyc_strain": "Cyclic, strain controlled"}
    if S.test == "dssu":
        MODES["cyc_recon"] = "Cyclic, then reconsolidate"
    if S.mode not in MODES:
        S.mode = "mono"
    st.selectbox("Loading", list(MODES), format_func=MODES.get, key="mode")
    a, b = st.columns(2)
    a.number_input("Initial σ′ᵥ (kPa)", 5.0, 2000.0, step=10.0, key="sv0")
    b.number_input("Initial K₀", 0.3, 2.0, step=0.05, key="K0", help="Ratio of horizontal to vertical effective stress at the start. 1 means isotropic.")
    cyc = S.mode.startswith("cyc")
    sh = "Shear" if T["kind"] == "dss" else "Axial"
    if comp:
        st.number_input("Final vertical stress (kPa)", 10.0, 10000.0, step=50.0, key="smax")
    elif not cyc:
        st.number_input(f"{sh} strain at the end (%)", 0.05, 39.0, step=1.0, key="strain")
    if T["kind"] == "tt":
        st.slider("Intermediate stress ratio b", 0.0, 1.0, step=0.05, key="b", help="b = (σ₂−σ₃)/(σ₁−σ₃): 0 is triaxial compression, 1 is triaxial extension.")
    if cyc:
        a, b = st.columns(2)
        if S.mode != "cyc_strain":
            a.number_input("Amplitude, " + ("τ" if T["kind"] == "dss" else "q") + " (kPa)", 0.5, 1000.0, step=1.0, key="amp")
            b.number_input("Mean value (kPa)", -500.0, 500.0, step=1.0, key="bias")
        else:
            a.number_input("Strain amplitude (%)", 0.001, 10.0, step=0.05, format="%.4g", key="amp_e")
        a, b = st.columns(2)
        a.number_input("Cycles", 1, 60, step=1, key="cycles")
        b.number_input("Stop at strain (%)", 0.5, 30.0, step=1.0, key="strain_limit")

    specs = []
    n = S.n or 1
    allowed = [k for k in MODELS if T.get("ps") or not MODELS[k].plane_strain_only]
    for slot in SLOTS[:n]:
        st.subheader("Model" if n == 1 else f"Model {slot}")
        if S[f"model_{slot}"] not in allowed:
            st.caption(f"{MODELS[S[f'model_{slot}']].name} needs a plane-strain or simple shear test, so another model is shown.")
            S[f"model_{slot}"] = "dm04"
        st.selectbox("Model", allowed, format_func=lambda k: MODELS[k].name, key=f"model_{slot}", label_visibility="collapsed", on_change=clear_name, args=(slot,))
        m = MODELS[S[f"model_{slot}"]]
        with st.expander("Parameters", expanded=n == 1):
            cols = st.columns(2)
            for j, q in enumerate([q for q in m.params if q.group == "Main"]):
                with cols[j % 2]:
                    param_input(slot, m, q)
            adv = [q for q in m.params if q.group != "Main"]
            if adv and st.toggle("More parameters", key=f"adv_{slot}"):
                cols = st.columns(2)
                for j, q in enumerate(adv):
                    with cols[j % 2]:
                        param_input(slot, m, q)
            st.button("Reset to defaults", key=f"reset_{slot}", on_click=reset_params, args=(slot,))
        par = tuple((q.key, S.get(pkey(slot, m.key, q.key), q.default)) for q in m.params)
        specs.append([S[f"name_{slot}"] or m.name, m.key, par])
    seen = [s[0] for s in specs]
    for slot, s in zip(SLOTS, specs):
        if seen.count(s[0]) > 1:
            s[0] = f"{s[0]} ({slot})"

setup = dict(test=S.test, sv0=S.sv0, K0=S.K0, mode=S.mode, b=S.b)
if comp:
    setup.update(smax=S.smax)
elif cyc:
    setup.update(cycles=int(S.cycles), strain_limit=S.strain_limit, fine=0.5, amp=S.amp_e if S.mode == "cyc_strain" else S.amp, bias=0.0 if S.mode == "cyc_strain" else S.bias)
else:
    setup.update(strain=S.strain)

# --- main area --------------------------------------------------------------------
title = f"{' vs '.join(s[0] for s in specs)}: {T['name'][0].lower() + T['name'][1:]}"
st.subheader(title)
if S.lesson is not None:
    st.info(LESSONS[S.lesson]["look"], icon=":material/visibility:")

if comp and S.smax <= S.sv0:
    st.error("The final vertical stress must be larger than the initial one.")
    st.stop()

try:
    with st.spinner("Running the test"):
        dark = (st.context.theme.type or "light") == "dark"
        html, frames, facts = simulate(tuple((a, b, c) for a, b, c in specs), tuple(sorted(setup.items())), title, dark)
except (ValueError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError) as err:
    st.error(f"This combination of parameters could not be simulated ({err}). Go back to the defaults and change one value at a time.")
    st.stop()

tab_anim, tab_theory, tab_data = st.tabs(["Animation", "Theory", "Data"])
with tab_anim:
    for text in dict.fromkeys(f["advice"] for f in facts if f["advice"]):
        st.warning(text)
    st.iframe(html, height=870, alt="Animated stress and strain paths with playback controls")
    st.download_button("Download this animation (HTML)", html, "soil-model-demo.html", "text/html", icon=":material/download:", on_click="ignore", help="One file that works offline in any browser, for lectures or sharing.")
with tab_theory:
    for key in dict.fromkeys(s[1] for s in specs):
        m = MODELS[key]
        st.markdown(f"### {m.name}")
        st.caption(m.family)
        st.write(m.blurb)
        for eq in m.equations:
            st.latex(eq)
        st.markdown("**Try this and know the limits**\n" + "\n".join(f"- {x}" for x in m.notes))
        st.markdown("**References**\n" + "\n".join(f"- {x}" for x in m.refs))
    with st.expander("Conventions used everywhere"):
        st.markdown("- Compression is positive. All stresses are effective stresses in kPa and strains are in percent.\n- y is vertical. σ′₁ is the principal stress that starts vertical and σ′₃ is the out-of-plane one, so the labels do not swap when the stress path crosses the hydrostatic axis.\n"
                    "- q = √(3J₂) is negative in extension. The Lode angle is 0° in triaxial compression and 60° in extension.\n- Every model is one material point under uniform stress: no shear bands, drainage gradients or boundary effects.")
with tab_data:
    for (label, _, _), d in zip(specs, frames):
        st.markdown(f"**{label}**")
        st.dataframe(d, height=280, hide_index=True)
        st.download_button(f"Download {label} (CSV)", d.to_csv(index=False).encode("utf-8-sig"), f"{label}.csv", "text/csv", key=f"csv_{label}", on_click="ignore")
st.caption("Teaching tool. The models are written from the published equations for single-element demonstrations and are not validated for design.")
