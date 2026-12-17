"""Streamlit app: California house price predictor with model choice, explanations,
prediction ranges, a nearby-prices map (with text alternatives), CSV batch mode and a model card.

Run locally:   streamlit run app.py
Artifacts:     model/models.pkl etc. (made by `python train.py`). If missing, the app trains on first
               launch; if that is impossible it falls back to model/linear_regression.pkl (baseline only).
"""
import logging
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hpp import batch, geo
from hpp.explain import explain
from hpp.modeling import dollars, predict_value
from hpp.spec import FEATURES, PRICE_UNIT, SPEC, typical_range_warnings
from hpp.store import load_artifacts, model_dir

BLUE, ORANGE, PURPLE = "#0072B2", "#D55E00", "#CC79A7"      # Okabe-Ito colour-blind-safe palette

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Preparing the models (first launch only, can take about 30 seconds)...")
def get_artifacts(directory: str, auto_train: bool):
    return load_artifacts(directory, auto_train=auto_train)


art = get_artifacts(model_dir(), os.environ.get("HPP_AUTO_TRAIN", "1") == "1")

st.title("🏠 California House Price Predictor")
st.caption("Predicts the median house value of a California block group from census features.")

if not art.models:
    st.error("No model files were found and automatic training failed. Run `python train.py` "
             "(needs internet once) or run the notebook, then restart the app.")
    st.stop()
if art.standin:
    st.warning("**Demo mode:** these models were trained on synthetic stand-in data, not the real "
               "California Housing dataset. Numbers below are not real results.")
for note in art.notes:
    st.info(note)

# ----------------------------------------------------------------- session defaults and callbacks
if "in_Latitude" not in st.session_state:
    st.session_state["preset"] = "Los Angeles"
    for name, (_, _, _, default, *_r) in SPEC.items():
        st.session_state[f"in_{name}"] = float(default)
    st.session_state["in_Latitude"], st.session_state["in_Longitude"] = geo.PRESETS["Los Angeles"]


def _apply_preset():
    p = st.session_state["preset"]
    if p in geo.PRESETS:
        st.session_state["in_Latitude"], st.session_state["in_Longitude"] = geo.PRESETS[p]


def _mark_custom():
    p = st.session_state.get("preset")
    here = (round(st.session_state["in_Latitude"], 2), round(st.session_state["in_Longitude"], 2))
    if p not in geo.PRESETS or here != tuple(round(x, 2) for x in geo.PRESETS[p]):
        st.session_state["preset"] = geo.CUSTOM


tab_predict, tab_compare, tab_batch, tab_card = st.tabs(
    ["Predict", "Compare models", "Batch (CSV)", "Model card"])


def metrics_line(bundle):
    m = bundle.get("metrics")
    if not m:
        return "Accuracy figures appear once `python train.py` has been run."
    t = m["test"]
    return (f"Test R² {t['R2']:.3f} · typical error about ±{dollars(t['MAE'])} (MAE) · "
            f"{dollars(t['RMSE'])} (RMSE)")


# =============================================================================== Predict tab
with tab_predict:
    keys = list(art.models)
    model_key = st.radio("Model", keys, format_func=lambda k: art.models[k]["label"],
                         horizontal=True, key="model_key",
                         help="The gradient boosting model is far more accurate; the linear ones are easy to interpret.")
    bundle = art.models[model_key]
    st.caption(metrics_line(bundle))

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Inputs")
        st.selectbox("Location preset", list(geo.PRESETS) + [geo.CUSTOM], key="preset",
                     on_change=_apply_preset,
                     help="Pick a city to fill in latitude and longitude, or choose Custom and type them.")
        values = {}
        cols = st.columns(2)
        for i, name in enumerate(FEATURES):
            label, lo, hi, _default, step, help_ = SPEC[name]
            with cols[i % 2]:
                values[name] = st.number_input(
                    label, min_value=lo, max_value=hi, step=step, help=help_ or None, key=f"in_{name}",
                    on_change=_mark_custom if name in ("Latitude", "Longitude") else None)

    row = pd.DataFrame([values], columns=bundle["features"])
    pv = predict_value(bundle, row).iloc[0]

    with right:
        st.subheader("Prediction")
        st.metric("Predicted median house value", dollars(pv["pred"]))
        if pd.notna(pv["low"]):
            iv = bundle["interval"]
            st.markdown(f"**Likely range ({iv['level']:.0%}):** {dollars(pv['low'])} to {dollars(pv['high'])}")
            st.caption(f"Based on this model's errors on its training data. On the held-out test set the range "
                       f"contained the true value {iv['test_coverage']:.0%} of the time.")
        else:
            st.caption("Prediction range unavailable until `python train.py` has been run.")
        problems = typical_range_warnings(values)
        if pv["clipped"]:
            problems.append("The raw model output was outside $0 to $500,000, so it was clipped. "
                            "Treat this prediction as unreliable.")
        if not geo.in_california_box(values["Latitude"], values["Longitude"]):
            problems.append("These coordinates are outside California; the model only learned from California.")
        for p in problems:
            st.warning(p)

        st.subheader("What moved the price")
        if bundle.get("background"):
            ex = explain(bundle, values)
            tbl = ex["table"]
            colors = [BLUE if v >= 0 else ORANGE for v in tbl["effect"]]
            fig = go.Figure(go.Bar(
                x=tbl["effect"], y=tbl["feature"], orientation="h", marker_color=colors,
                text=[f"{v:+,.0f}" for v in tbl["effect"]], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:+,.0f} USD<extra></extra>"))
            span = max(float(tbl["effect"].abs().max()), 1.0)
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(title="Effect on predicted price (USD) versus a typical block",
                                         range=[-span * 1.35, span * 1.35]),
                              yaxis=dict(autorange="reversed", automargin=True), showlegend=False)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
            up, down = tbl[tbl["effect"] > 0], tbl[tbl["effect"] < 0]
            bits = []
            if len(up):
                bits.append(f"Biggest push up: **{up.iloc[0]['feature']}** ({up.iloc[0]['effect']:+,.0f} USD).")
            if len(down):
                bits.append(f"Biggest push down: **{down.iloc[0]['feature']}** ({down.iloc[0]['effect']:+,.0f} USD).")
            st.markdown(" ".join(bits) or "No single input moved the price noticeably.")
            st.caption(f"A typical block (median inputs) is predicted at about ${ex['typical_prediction']:,.0f}. "
                       "Each bar swaps one input for the typical value; for non-linear models this is an approximation "
                       "and bars need not add up exactly.")
            with st.expander("Table view of these effects"):
                st.dataframe(tbl.round(2), hide_index=True, width="stretch")
        else:
            st.caption("Explanations appear once `python train.py` has been run.")

    # ------------------------------------------------------------------ nearby prices map
    st.divider()
    st.subheader("Actual prices near this location")
    ref = art.reference
    if ref is None or ref.empty:
        st.info("The nearby-prices map needs `model/reference_sample.csv`, which `python train.py` creates.")
    else:
        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            k = st.slider("Number of nearby blocks", 5, 40, 15, help="Closest real block groups to the chosen point.")
        with c2:
            show_map = st.checkbox("Show map", value=True,
                                   help="Turn off for a text-only view (screen readers, slow connections). "
                                        "The same information is always given in the summary and table.")
        with c3:
            basemap = st.radio("Map background", ["Street map", "Plain (no internet tiles)"], horizontal=True,
                               disabled=not show_map,
                               help="Choose Plain if the street map stays blank, for example on a restricted network.")
        near = geo.nearby(ref, values["Latitude"], values["Longitude"], k)
        st.markdown(geo.summarize(near))
        if near["distance_km"].max() > 50:
            st.warning("The nearest data points are far away, so this area is sparsely covered.")

        if show_map:
            try:
                plot = near.assign(value_label=near["value_usd"].map("${:,.0f}".format),
                                   dist_label=near["distance_km"].map("{:.1f} km".format))
                fig = px.scatter_map(
                    plot, lat="Latitude", lon="Longitude", color="value_usd", size_max=14,
                    color_continuous_scale="Viridis", hover_name="value_label",
                    hover_data={"dist_label": True, "value_usd": False, "Latitude": False, "Longitude": False},
                    labels={"value_usd": "Median value (USD)", "dist_label": "Distance"},
                    zoom=9, height=460,
                    map_style="open-street-map" if basemap == "Street map" else "white-bg")
                fig.update_traces(marker=dict(size=13, opacity=0.9))
                if basemap != "Street map":        # no tiles to orient by, so label nearby cities instead
                    names = list(geo.PRESETS)
                    fig.add_trace(go.Scattermap(
                        lat=[geo.PRESETS[n][0] for n in names], lon=[geo.PRESETS[n][1] for n in names],
                        mode="markers+text", text=names, textposition="top right",
                        marker=dict(size=6, color="#555555"), name="Cities", hoverinfo="text", showlegend=True))
                fig.add_trace(go.Scattermap(
                    lat=[values["Latitude"]], lon=[values["Longitude"]], mode="markers",
                    marker=dict(size=22, color=PURPLE), name="Your location", hovertext=["Your location"],
                    hoverinfo="text", showlegend=True))
                fig.update_layout(margin=dict(l=0, r=0, t=0, b=70),
                                  legend=dict(orientation="h", y=1.02, x=0))
                lats = list(near["Latitude"]) + [values["Latitude"]]
                lons = list(near["Longitude"]) + [values["Longitude"]]
                view = geo.fit_view(lats, lons)
                fig.update_layout(     # fit all points at any screen width; colour bar below the map
                    map=dict(center=dict(lat=view["lat"], lon=view["lon"]), zoom=view["zoom"]),
                    coloraxis_colorbar=dict(orientation="h", yanchor="top", y=-0.02, x=0.5, xanchor="center",
                                            len=0.9, thickness=12, title=dict(text="Median value (USD)", side="top")))
                st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": True})
                st.caption("Colour shows actual median value (dark purple = lower, yellow = higher); the large pink "
                           "dot is your location. Street map © OpenStreetMap contributors.")
            except Exception:
                logging.getLogger("hpp.app").exception("map rendering failed")
                st.warning("The map could not be drawn here. The summary and table below hold the same information.")

        with st.expander("Table view of nearby blocks (text alternative to the map)", expanded=True):
            show = near[["distance_km", "value_usd", "MedInc", "HouseAge", "Latitude", "Longitude"]]
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "distance_km": st.column_config.NumberColumn("Distance (km)", format="%.1f"),
                "value_usd": st.column_config.NumberColumn("Actual median value (USD)", format="localized"),
                "MedInc": st.column_config.NumberColumn("Median income (x $10k)", format="%.1f"),
                "HouseAge": st.column_config.NumberColumn("House age", format="%d"),
            })
            st.download_button("Download this table (CSV)", show.to_csv(index=False), "nearby_blocks.csv", "text/csv")

# ============================================================================ Compare models tab
with tab_compare:
    st.subheader("How the models compare")
    have_metrics = all(b.get("metrics") for b in art.models.values())
    if not have_metrics:
        st.info("Comparison needs the full model set. Run `python train.py` to create it.")
    else:
        rows = []
        for b in art.models.values():
            t, iv = b["metrics"]["test"], b["interval"]
            rows.append({"Model": b["label"], "MAE (USD)": round(t["MAE"] * PRICE_UNIT),
                         "RMSE (USD)": round(t["RMSE"] * PRICE_UNIT), "Test R²": round(t["R2"], 3),
                         "CV R² (5-fold)": f"{b['metrics']['cv_r2_mean']:.3f} ± {b['metrics']['cv_r2_std']:.3f}",
                         f"{iv['level']:.0%} range coverage": f"{iv['test_coverage']:.0%}"})
        comp = pd.DataFrame(rows)
        st.dataframe(comp, hide_index=True, width="stretch")
        fig = px.bar(comp, x="Test R²", y="Model", orientation="h", text="Test R²", color_discrete_sequence=[BLUE])
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        st.caption("Higher R² and lower MAE/RMSE are better. Cross-validation uses shuffled folds.")

        st.subheader("Your current inputs, every model")
        same = pd.DataFrame([values], columns=FEATURES)
        out = []
        for b in art.models.values():
            p = predict_value(b, same).iloc[0]
            out.append({"Model": b["label"], "Prediction": dollars(p["pred"]),
                        "Likely range": f"{dollars(p['low'])} to {dollars(p['high'])}" if pd.notna(p["low"]) else "n/a"})
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")

# ================================================================================== Batch tab
with tab_batch:
    st.subheader("Predict many rows from a CSV")
    st.markdown("Columns needed: " + ", ".join(f"`{c}`" for c in FEATURES) + ". Extra columns are kept.")
    st.download_button("Download CSV template", batch.template_csv(), "house_price_template.csv", "text/csv")
    up = st.file_uploader("Upload a CSV", type=["csv"], help=f"Up to {batch.MAX_ROWS:,} rows.")
    if up is not None:
        try:
            frame = batch.read_csv(up.getvalue())
            result, issues = batch.predict_csv(frame, art.models[model_key])
            st.success(f"Predicted {int(result['predicted_value_usd'].notna().sum()):,} of {len(result):,} rows "
                       f"with **{art.models[model_key]['label']}**.")
            for msg in issues:
                st.warning(msg)
            st.dataframe(result.head(50), hide_index=True, width="stretch")
            if len(result) > 50:
                st.caption(f"Showing the first 50 of {len(result):,} rows. The download has all of them.")
            st.download_button("Download results (CSV)", result.to_csv(index=False), "predictions.csv", "text/csv")
        except batch.BatchError as exc:
            st.error(str(exc))

# ================================================================================ Model card tab
with tab_card:
    b = art.models[model_key]
    st.subheader(f"Model card: {b['label']}")
    meta = b.get("meta", {})
    st.markdown(f"""
**Intended use.** Educational demo of a regression workflow. It estimates the *median* house value of a
California census block group (about 1,400 people), not the price of any individual home.

**Data.** California Housing (1990 census), 20,640 block groups, 8 numeric inputs. The target is capped at
about $500,000, so very expensive areas are under-represented.
{"**This model was trained on synthetic stand-in data, not the real dataset.**" if meta.get("data_source") == "standin" else ""}

**Known limits.**
- Prices are from 1990 census data, so they do not reflect today's market.
- The linear models cannot capture non-linear effects such as location, and may output negative values (the app clips them).
- Errors are larger for expensive areas, and the range shown is one width for all inputs.
- Inputs far outside the typical ranges are unreliable; the app warns when that happens.
""")
    if b.get("metrics"):
        m = b["metrics"]
        st.dataframe(pd.DataFrame({"Train": m["train"], "Test": m["test"]}).T.round(3), width="stretch")
        st.caption(f"5-fold cross-validated R² (shuffled folds): {m['cv_r2_mean']:.3f} ± {m['cv_r2_std']:.3f}")
    st.caption(f"Trained {meta.get('trained_at', 'n/a')} on {meta.get('n_train', 'n/a')} rows · "
               f"scikit-learn {meta.get('sklearn', 'n/a')} · data source: {meta.get('data_source', 'n/a')}")

st.divider()
st.caption("Educational model: predictions are for a block group's median value, not an individual house.")
