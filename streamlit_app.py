"""G1-SynBio microscopy results viewer (Streamlit).

Shows absolute expression level and nuclear enrichment factor (NEF) per strain from the per-cell
table produced by the local Cellpose analysis app. Raw ND2 images are processed on the lab PC;
this app only reads data/cells.csv.gz, data/setup.json, data/images.json and data/qc.zip.
"""
import copy, io, json, os, zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import PROT_ORDER, compute, quant

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CH_HEX = {"GFP": "#257de0", "RFP": "#f47230"}
CH_FILL = {"GFP": "rgba(37,125,224,0.28)", "RFP": "rgba(244,114,48,0.28)"}

st.set_page_config(page_title="G1-SynBio microscopy results", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_default():
    cells = pd.read_csv(os.path.join(DATA, "cells.csv.gz"))
    setup = json.load(open(os.path.join(DATA, "setup.json"), encoding="utf-8-sig"))
    images = json.load(open(os.path.join(DATA, "images.json"), encoding="utf-8"))
    return cells, setup, images


@st.cache_data
def load_qc_names():
    p = os.path.join(DATA, "qc.zip")
    if not os.path.exists(p):
        return []
    with zipfile.ZipFile(p) as z:
        return z.namelist()


@st.cache_data(max_entries=40)
def qc_image(name):
    with zipfile.ZipFile(os.path.join(DATA, "qc.zip")) as z:
        return z.read(name)


@st.cache_data(max_entries=8)
def run_compute(cells, setup_json, opts_json):
    return compute(cells, json.loads(setup_json), json.loads(opts_json))


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    v = float(v)
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 1e-2):
        return f"{v:.{digits}g}"
    return f"{v:,.{max(0, digits - len(str(int(abs(v)))))}f}" if abs(v) < 1000 else f"{v:,.0f}"


cells, setup0, images = load_default()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Options")
with st.sidebar.expander("Use another batch (optional)"):
    st.caption("Upload cells_raw.csv (and its setup.json) from a local run of the analysis app. "
               "Uploads are only kept for this browser session.")
    up_cells = st.file_uploader("cells_raw.csv", type=["csv", "gz"])
    up_setup = st.file_uploader("setup.json", type=["json"])
    if up_cells is not None:
        cells = pd.read_csv(up_cells, compression="gzip" if up_cells.name.endswith(".gz") else None)
        images = []
    if up_setup is not None:
        setup0 = json.loads(up_setup.getvalue().decode("utf-8-sig"))

setup = copy.deepcopy(setup0)
wells_meta = setup["wells"]

opts = {
    "exclude_saturated": st.sidebar.checkbox("Exclude cells with saturated pixels", True),
    "only_distinct": st.sidebar.checkbox("Enrichment only for cells with a distinct nucleus", False),
    "k_expr": st.sidebar.number_input("Expressing cell = signal > k × autofluorescence SD", 0.0, 50.0, 3.0, 0.5),
    "outliers": st.sidebar.selectbox("Outliers", ["off", "exclude", "keep"], format_func={
        "off": "don't mark (all cells used)", "exclude": "show separately, exclude from statistics",
        "keep": "show separately, keep in statistics"}.get),
    "outlier_k": st.sidebar.number_input("Outlier fence (× IQR)", 0.5, 10.0, 1.5, 0.5),
    "calib_mode": st.sidebar.selectbox("Calibration", ["log_slope1", "lin0"], index=0 if setup.get("calib_mode") != "lin0" else 1,
                                       format_func={"log_slope1": "proportional, geometric-mean fit",
                                                    "lin0": "proportional, least squares through origin"}.get),
}
style = st.sidebar.selectbox("Plot style", ["violin", "violin + cells", "dots (cells)"])

st.sidebar.subheader("Calibration inputs")
st.sidebar.caption("Protein copies per cell of the reference strains (e.g. SGD 'Protein abundance', "
                   "Ho et al. 2018). Empty = not used for calibration.")
copies = dict(setup.get("copies") or {})
for p in PROT_ORDER:
    v = copies.get(p)
    txt = st.sidebar.text_input(f"{p} ({setup.get('localization', {}).get(p, '')})", "" if v in (None, "") else str(v), key=f"cp_{p}")
    try:
        copies[p] = float(txt.replace(",", "")) if txt.strip() else None
    except ValueError:
        copies[p] = None
        st.sidebar.warning(f"{p}: not a number")
setup["copies"] = copies
st.sidebar.caption("Brightness of the synthetic FP relative to mNG (GFP) / mSc (RFP). Applied to samples only.")
B = dict(setup.get("brightness") or {"GFP": 1, "RFP": 1})
B["GFP"] = st.sidebar.number_input("synGFP / mNG brightness", 0.01, 100.0, float(B.get("GFP") or 1), 0.05)
B["RFP"] = st.sidebar.number_input("synRFP / mSc brightness", 0.01, 100.0, float(B.get("RFP") or 1), 0.05)
setup["brightness"] = B

st.sidebar.subheader("Images and controls")
all_imgs = sorted({f"{w}_P{p}" for w, p in zip(cells["well"], cells["pos"])} | set(setup.get("excluded", [])))
def img_label(k):
    w, i = k.split("_P")
    return f"{w} P{int(i) + 1} · {wells_meta.get(w, {}).get('name', '')}"


setup["excluded"] = st.sidebar.multiselect("Excluded images", all_imgs, [x for x in setup.get("excluded", []) if x in all_imgs],
                                           format_func=img_label,
                                           help="Pre-filled with the images flagged by the batch QC (out of focus / clumps).")
ctrl = sorted(w for w, m in wells_meta.items() if m.get("role") in ("control", "wildtype") and m.get("has_images"))
setup["af_wells"] = st.sidebar.multiselect("Autofluorescence wells", ctrl, [w for w in setup.get("af_wells", []) if w in ctrl])
setup["calib_mode"] = opts["calib_mode"]

R = run_compute(cells, json.dumps(setup, sort_keys=True), json.dumps(opts, sort_keys=True))

# ----------------------------------------------------------------------------- charts
def strip_chart(strains, key, ylab, allow_log, ref_line=None):
    rows = R["use"]
    if strains.empty:
        st.info("Nothing to show.")
        return
    allv = []
    groups = []
    for _, s in strains.iterrows():
        g = rows[(rows["strain"] == s["strain"]) & (rows["channel"] == s["channel"])]
        groups.append((s, g))
        allv.append(g[key].to_numpy(float))
    allv = np.concatenate(allv) if allv else np.array([])
    allv = allv[np.isfinite(allv)]
    if not allv.size:
        st.info("No calibration yet: enter copy numbers in the sidebar." if key in ("molecules", "conc_uM") else "No values.")
        return
    pos = allv[allv > 0]
    use_log = bool(allow_log and pos.size > 0.9 * allv.size and quant(pos, .99) / max(quant(pos, .01), 1e-12) > 30)
    tf = (lambda v: np.log10(np.where(v > 0, v, np.nan))) if use_log else (lambda v: v)
    mark = opts["outliers"] != "off"
    fig = go.Figure()
    lows, highs = [], []
    for i, (s, g) in enumerate(groups):
        label = f"{s['strain']}" + (f" ({s['channel']})" if (strains["strain"] == s["strain"]).sum() > 1 else "")
        v = g[key].to_numpy(float)
        out = g["outlier_" + key].to_numpy(int) == 1 if mark else np.zeros(len(g), bool)
        t_in = tf(v[~out]); t_in = t_in[np.isfinite(t_in)]
        if not t_in.size:
            continue
        lows.append(np.quantile(t_in, .01)); highs.append(np.quantile(t_in, .99))
        col, fill = CH_HEX[s["channel"]], CH_FILL[s["channel"]]
        if style.startswith("violin"):
            fig.add_trace(go.Violin(x=[label] * t_in.size, y=t_in, name=label, line_color=col, fillcolor=fill,
                                    box_visible=True, meanline_visible=False, spanmode="hard", width=0.8,
                                    points="all" if style == "violin + cells" else False, pointpos=0, jitter=0.4,
                                    marker=dict(size=2, opacity=0.35), hoverinfo="skip", showlegend=False))
        else:
            jit = (np.random.default_rng(i).random(t_in.size) - 0.5) * 0.6
            fig.add_trace(go.Box(x=[label] * t_in.size, y=t_in, name=label, line_color=col, fillcolor="rgba(0,0,0,0)",
                                 boxpoints="all", jitter=0.5, pointpos=0, marker=dict(size=2.5, opacity=0.4, color=col),
                                 showlegend=False, hoverinfo="skip"))
        if mark and out.any():
            t_out = tf(v[out]); t_out = t_out[np.isfinite(t_out)]
            fig.add_trace(go.Scatter(x=[label] * t_out.size, y=t_out, mode="markers", showlegend=False,
                                     marker=dict(symbol="circle-open", size=6, color=col), hoverinfo="skip"))
        wm = [w for w in s["_well_medians"] if np.isfinite(w.get(key_well(key), np.nan))]
        if wm:
            y = tf(np.array([w[key_well(key)] for w in wm], float))
            fig.add_trace(go.Scatter(x=[label] * len(wm), y=y, mode="markers", showlegend=False,
                                     marker=dict(symbol="diamond", size=10, color="white", line=dict(color="#222", width=1.5)),
                                     text=[f"well {w['well']}: {fmt(w[key_well(key)])}" for w in wm], hoverinfo="text"))
    lo, hi = min(lows), max(highs)
    if ref_line is not None:
        fig.add_hline(y=ref_line, line_dash="dash", line_color="#888")
        lo, hi = min(lo, ref_line), max(hi, ref_line)
    pad = (hi - lo) * 0.08 or 0.5
    yaxis = dict(title=ylab, range=[lo - pad, hi + pad], zeroline=False)
    if use_log:
        tv = np.arange(np.floor(lo - pad), np.ceil(hi + pad) + 1)
        ticks = sorted({x + np.log10(m) for x in tv for m in (1, 2, 5)})
        yaxis.update(title=ylab + " (log scale)", tickvals=ticks, ticktext=[f"{10 ** t:,.0f}" if t >= 0 else f"{10 ** t:.2g}" for t in ticks])
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), yaxis=yaxis, xaxis=dict(tickangle=-35),
                      violingap=0.15, plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#eee")
    st.plotly_chart(fig, width="stretch")


def key_well(key):
    return {"intensity_AU_per_px": "I", "integrated_AU": "A", "molecules": "mol", "conc_uM": "uM"}.get(key, key)


def cal_chart(C, ch):
    pts = [r for r in C["refs"] if r["copies"] and r["medInt"] > 0]
    if not pts:
        return
    x = np.array([r["copies"] for r in pts]); y = np.array([r["medInt"] for r in pts])
    fig = go.Figure(go.Scatter(x=x, y=y, mode="markers+text", text=[r["strain"] for r in pts], textposition="top center",
                               marker=dict(size=10, color=CH_HEX[ch])))
    xx = np.geomspace(x.min() / 2, x.max() * 2, 20)
    fig.add_trace(go.Scatter(x=xx, y=C["s"] * xx, mode="lines", line=dict(color="#666", dash="dash"), name="fit"))
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      xaxis=dict(type="log", title="copies per cell (entered)", gridcolor="#eee"),
                      yaxis=dict(type="log", title="median integrated intensity (AU/cell)", gridcolor="#eee"))
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------- page
st.title("G1-SynBio microscopy results")
st.caption("Absolute expression level and nuclear enrichment factor per strain. Cells segmented with Cellpose "
           "(yeast_BF_cp3) on brightfield; images processed locally. Changes in the sidebar apply to this session only.")
tab_res, tab_qc, tab_tab, tab_m = st.tabs(["Results", "Segmentation QC", "Tables & downloads", "Method"])

with tab_res:
    c1, c2, c3 = st.columns(3)
    c1.metric("Cell measurements used", f"{len(R['use']):,}")
    c2.metric("Images excluded", len(setup["excluded"]))
    c3.metric("Strains", len(R["strains"]))
    st.subheader("Autofluorescence (subtracted from every cell)")
    a1, a2 = st.columns(2)
    for col, ch in zip((a1, a2), ("GFP", "RFP")):
        A = R["AF"][ch]
        col.metric(f"{ch} AU/px (mean ± SD)", f"{fmt(A['mean'])} ± {fmt(A['sd'])}", help=f"n = {A['n']} cells from {', '.join(setup['af_wells']) or 'no wells'}")

    st.subheader("Absolute calibration with reference strains")
    if not any(R["CAL"].get(ch, {}).get("n") for ch in ("GFP", "RFP")):
        st.warning("Enter protein copy numbers in the sidebar to convert intensities into molecules per cell. "
                   "Until then only intensity (AU) and enrichment are reported.")
    cc = st.columns(2)
    for col, ch in zip(cc, ("GFP", "RFP")):
        C = R["CAL"].get(ch)
        with col:
            st.markdown(f"**{ch} channel ({'mNG' if ch == 'GFP' else 'mSc'} references)**")
            if not C:
                continue
            if np.isfinite(C["s"]):
                msg = f"Scale factor s = {fmt(C['s'])} AU per molecule ({C['n']} references)"
                if C["fit"]:
                    msg += f" · free log–log fit: slope {C['fit']['slope']:.2f}, R² = {C['fit']['r2']:.3f}"
                st.caption(msg)
            st.dataframe(pd.DataFrame([{"reference": r["strain"], "loc.": r["loc"], "wells": r["wells"], "cells": r["n"],
                                        "saturated": r["nSat"], "median AU/px": r["medI"], "median AU/cell": r["medInt"],
                                        "copies entered": r["copies"], "predicted copies": r["pred"],
                                        "pred/entered": (r["pred"] / r["copies"]) if r["copies"] else np.nan}
                                       for r in C["refs"]]), hide_index=True, width="stretch")
            cal_chart(C, ch)

    st.subheader("Expression level per strain")
    any_cal = any(R["CAL"].get(ch, {}).get("n") for ch in ("GFP", "RFP"))
    m1, m2 = st.columns(2)
    metrics = {"molecules": "molecules / cell", "conc_uM": "concentration (µM)",
               "intensity_AU_per_px": "mean intensity (AU/px)", "integrated_AU": "integrated intensity (AU/cell)"}
    metric = m1.selectbox("Measure", list(metrics), index=0 if any_cal else 2, format_func=metrics.get)
    grp = m2.selectbox("Strains", ["samples + references", "samples only", "all strains"])
    S = R["strains"]
    pick = {"samples only": S["role"] == "sample", "samples + references": S["role"].isin(["sample", "reference"]),
            "all strains": S["role"].notna()}[grp] if not S.empty else []
    st.caption("Violin = distribution of single cells · box = interquartile range and median · ◆ = replicate well median"
               + (" · ○ = outlier" if opts["outliers"] != "off" else "")
               + " · blue = GFP/mNG, orange = RFP/mSc")
    strip_chart(S[pick] if len(S) else S, metric, metrics[metric], True)

    st.subheader("Nuclear enrichment per strain")
    modes = {"NEF": ("ratio (nucleus / cytoplasm)", 1.0, "Per cell: (nucleus − AF) / (cytoplasmic ring − AF), expressing cells only. "
                     "The dashed line at 1 means no enrichment."),
             "NEF_pct": ("% enrichment over cytoplasm", 0.0, "Per cell: (NEF − 1) × 100: how many percent brighter the nucleus is than "
                         "the surrounding cytoplasm. 0 % = no enrichment, 200 % = nucleus 3× brighter, negative = nuclear exclusion."),
             "nuclear_fraction_pct": ("% of cell signal in the nucleus", None, "Per cell: nuclear signal × nuclear area ÷ total cell signal × 100, "
                                      "both autofluorescence-corrected. Single 2D widefield plane, so approximate.")}
    mode = st.selectbox("Show as", list(modes), format_func=lambda k: modes[k][0])
    st.caption(modes[mode][2] + " The cytoplasmic references (PGK1, ENO2, CDC19) give the baseline of this method; SEM1 and MSN5 are nuclear.")
    if len(S):
        strip_chart(S[pick & ~S["role"].isin(["control", "wildtype"])], mode, modes[mode][0], False, modes[mode][1])

with tab_qc:
    names = set(load_qc_names())
    if not images or not names:
        st.info("No segmentation QC images for this data set.")
    else:
        st.caption("Left: Cellpose cell outlines on brightfield. Right: nucleus (magenta) and cytoplasmic ring (yellow) on the measured "
                   "channel. 'classical' = cells found by the threshold method on the same image (cross-check).")
        wl = sorted({i["well"] for i in images})
        w = st.selectbox("Well", wl, format_func=lambda x: f"{x} · {wells_meta.get(x, {}).get('name', '')}")
        for info in sorted((i for i in images if i["well"] == w), key=lambda i: i["pos"]):
            key = f"{info['well']}_P{info['pos']}"
            flags = []
            if info.get("qc_flag"):
                flags.append("⚠ flagged")
            if key in setup["excluded"]:
                flags.append("excluded")
            st.markdown(f"**{info['well']} P{info['pos'] + 1}** · {info['n_cells']} cells"
                        + (f" (classical {info['n_classic']})" if info.get("n_classic") is not None else "")
                        + f" · brightfield range {info.get('bf_range')}" + (" · " + ", ".join(flags) if flags else ""))
            if info.get("qc") in names:
                st.image(qc_image(info["qc"]), width="stretch")

with tab_tab:
    cols = {"strain": "strain", "channel": "ch", "wells": "wells", "n_cells": "cells", "n_expressing": "expressing",
            "n_outliers_expression": "outliers (expr.)", "n_outliers_NEF": "outliers (NEF)",
            "median_intensity_AU_per_px": "median AU/px", "median_integrated_AU": "median AU/cell",
            "median_molecules_per_cell": "median molecules/cell", "replicate_mean_of_well_medians_molecules": "replicate mean (mol.)",
            "replicate_sd_of_well_medians_molecules": "replicate SD (mol.)", "median_conc_uM": "median µM",
            "median_NEF": "median NEF", "NEF_q25": "NEF q25", "NEF_q75": "NEF q75", "median_NEF_pct": "median % enrichment",
            "median_nuclear_fraction_pct": "median % signal in nucleus", "replicate_mean_of_well_medians_NEF": "replicate mean NEF",
            "replicate_sd_of_well_medians_NEF": "replicate SD NEF", "pct_distinct_nucleus": "% distinct nucleus",
            "median_volume_fL": "median vol fL"}
    if opts["outliers"] == "off":
        cols = {k: v for k, v in cols.items() if not k.startswith("n_outliers")}

    def show(df):
        if df.empty:
            st.info("No data.")
            return
        st.dataframe(df[list(cols)].rename(columns=cols), hide_index=True, width="stretch")

    def csv(df):
        return df[[c for c in df.columns if not c.startswith("_")]].to_csv(index=False).encode()

    st.subheader("Summary per strain (replicates pooled)")
    st.caption("Replicate mean ± SD = mean and SD of the per-well medians (biological replicates).")
    show(R["strains"])
    st.subheader("Summary per well")
    show(R["wells"])
    d1, d2, d3 = st.columns(3)
    if len(R["strains"]):
        d1.download_button("Download summary_per_strain.csv", csv(R["strains"]), "summary_per_strain.csv", "text/csv")
        d2.download_button("Download summary_per_well.csv", csv(R["wells"]), "summary_per_well.csv", "text/csv")
        d3.download_button("Download cells_with_results.csv", csv(R["rows"]), "cells_with_results.csv", "text/csv")

with tab_m:
    st.markdown("""
**Image processing** (done locally with the analysis app on the ND2 files; Nikon 60×, 0.108 µm/px):

1. **Dark subtraction:** the camera dark frame is subtracted from every fluorescence channel.
2. **Flat-field correction:** GFP and RFP are divided by a smoothed, mean-normalised illumination profile from the mNG-max (GFP) and mSc-max (RFP) wells.
3. **Cell segmentation with Cellpose:** brightfield is divided by its large-scale background and segmented with the Cellpose model `yeast_BF_cp3` (diameter 45 px). Objects are then filtered: area 700–8000 px, solidity ≥ 0.8, not touching the border. As a cross-check every image is also segmented with a classical threshold method. An image is flagged (and excluded by default) if Cellpose finds fewer than half as many cells there (usually out of focus), or if its brightfield range indicates clumps.
4. **Local background:** the median of cell-free pixels is subtracted per channel.
5. **Nucleus and cytoplasm:** the nucleus is the brightest compact region inside the cell (a 9 px disc at the brightest point if none is distinct). The cytoplasm is a ring 2–7 px around it.

**Statistics** (computed in this app, so they update when you change the sidebar):

- **Autofluorescence (AF):** mean per-pixel signal of control-well cells, subtracted from every cell.
- **Intensity:** I = mean − AF (AU/px); integrated = I × area (AU/cell).
- **NEF:** (nucleus − AF) / (ring − AF), expressing cells only (I > k × AF SD). Also shown as % enrichment = (NEF − 1) × 100 and as % of the cell signal in the nucleus.
- **Calibration:** proportional fit of the reference strains' median integrated intensity against the entered copy numbers. Molecules = integrated / (s × brightness factor); the brightness factor applies to samples (synthetic FP vs mNG/mSc) only.
- **Concentration:** µM = molecules / (602.2 × volume in fL), with the volume from a prolate ellipsoid fitted to the 2D outline (approximate).
- **Outliers:** optional Tukey fences per strain (k × IQR), on log10 for expression and linear for NEF.

**Caveats:** without a nuclear marker, the NEF of cytoplasmic proteins sits slightly above 1 (the brightest region is chosen as the nucleus). Volumes from 2D outlines are rough.
""")
