"""Statistics for the G1-SynBio results viewer.

Python port of the calculations in the local analysis app (analysis_app_cellpose/index.html, compute()):
autofluorescence, background-corrected intensity, nuclear enrichment factor (NEF), outliers,
absolute calibration with reference strains, molecules per cell, concentration and summaries.
The per-cell input table (cells_raw.csv) is produced by the local Cellpose pipeline.
"""
import numpy as np
import pandas as pd

PROT_ORDER = ["PGK1", "ENO2", "CDC19", "SEM1", "MSN5", "PDR5", "SNQ2"]
LINEAR_KEYS = ["NEF", "NEF_pct", "nuclear_fraction_pct"]  # analysed on a linear (not log) scale
ROLE_ORDER = {"sample": 0, "reference": 1, "control": 2, "wildtype": 3}
AVOGADRO_PER_FL_UM = 602.214  # molecules per fL per uM


def _fin(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def median(a):
    b = _fin(a)
    return float(np.median(b)) if b.size else np.nan


def mean(a):
    b = _fin(a)
    return float(b.mean()) if b.size else np.nan


def sd(a):
    b = _fin(a)
    return float(b.std(ddof=1)) if b.size >= 2 else np.nan


def quant(a, q):
    b = _fin(a)
    return float(np.quantile(b, q)) if b.size else np.nan


def compute(cells, setup, opts):
    """cells: DataFrame of the per-cell table; setup: dict (wells, af_wells, copies, brightness, ...);
    opts: exclude_saturated, only_distinct, k_expr, outliers ('off'|'exclude'|'keep'), outlier_k, calib_mode."""
    wells_meta = setup["wells"]
    excluded = set(setup.get("excluded", []))
    excl_sat, only_distinct = opts["exclude_saturated"], opts["only_distinct"]
    K, OM, Kf = float(opts["k_expr"]), opts["outliers"], float(opts["outlier_k"])
    EX = OM == "exclude"

    c = cells[cells["well"].isin(list(wells_meta))].copy()
    c = c[~(c["well"] + "_P" + c["pos"].astype(str)).isin(excluded)]

    # autofluorescence: mean per-pixel signal of control-well cells
    AF = {}
    for ch in ("GFP", "RFP"):
        sel = c["well"].isin(setup.get("af_wells", []))
        if excl_sat:
            sel &= c[f"{ch}_sat"] == 0
        v = c.loc[sel, f"{ch}_mean"].to_numpy(float)
        AF[ch] = {"mean": mean(v), "sd": sd(v), "n": int(_fin(v).size), "median": median(v)}

    # one row per cell and measured channel
    parts = []
    for w, g in c.groupby("well", sort=False):
        m = wells_meta[w]
        chans = [m["channel"]] if m.get("channel") in ("GFP", "RFP") else ["GFP", "RFP"]
        for ch in chans:
            af = AF[ch]["mean"] if np.isfinite(AF[ch]["mean"]) else 0.0
            afsd = AF[ch]["sd"] if np.isfinite(AF[ch]["sd"]) else 0.0
            I = g[f"{ch}_mean"].astype(float) - af
            nuc = pd.to_numeric(g[f"{ch}_nuc"], errors="coerce") - af
            cyt = pd.to_numeric(g[f"{ch}_cyt"], errors="coerce") - af
            expressing = I > K * afsd
            nef = np.where(expressing & (cyt > 0), nuc / cyt.where(cyt != 0), np.nan)
            if only_distinct:
                nef = np.where(g[f"{ch}_nuc_distinct"].astype(bool), nef, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                nf = np.where(np.isfinite(nef) & (I > 0), 100 * nuc * g[f"{ch}_nuc_px"] / (I * g["area_px"]), np.nan)
            nf = np.clip(nf, 0, 100)
            parts.append(pd.DataFrame({
                "strain": m["name"], "role": m["role"], "channel": ch, "protein": m.get("protein") or "",
                "well": w, "position": g["pos"].astype(int) + 1, "cell": g["cell"],
                "area_um2": g["area_um2"], "volume_fL": g["volume_fL"], "saturated": g[f"{ch}_sat"].astype(int),
                "bg_subtracted_mean": g[f"{ch}_mean"], "autofluorescence": af,
                "intensity_AU_per_px": I, "integrated_AU": I * g["area_px"],
                "nucleus_AU_per_px": nuc, "cytoplasm_AU_per_px": cyt,
                "nucleus_distinct": g[f"{ch}_nuc_distinct"], "expressing": expressing.astype(int),
                "NEF": nef, "NEF_pct": (nef - 1) * 100,
                "nucleus_area_px": g[f"{ch}_nuc_px"], "cell_area_px": g["area_px"], "nuclear_fraction_pct": nf,
            }))
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if rows.empty:
        return {"AF": AF, "rows": rows, "use": rows, "CAL": {}, "strains": pd.DataFrame(), "wells": pd.DataFrame()}
    rows["molecules"] = np.nan
    rows["conc_uM"] = np.nan
    use_mask = ~((rows["saturated"] == 1) & excl_sat)

    def flag_outliers(keys):
        # Tukey fences per strain and channel; expression on log10, NEF-type measures linear
        for key in keys:
            col = "outlier_" + key
            rows[col] = 0
            if OM == "off":
                continue
            for _, idx in rows[use_mask].groupby(["strain", "channel"]).groups.items():
                v = rows.loc[idx, key].to_numpy(float)
                if key in LINEAR_KEYS:
                    t = v
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        t = np.where(np.isnan(v), np.nan, np.where(v > 0, np.log10(np.where(v > 0, v, 1)), -np.inf))
                ft = t[np.isfinite(t)]
                if ft.size < 8:
                    continue
                q1, q3 = np.quantile(ft, [0.25, 0.75])
                lo, hi = q1 - Kf * (q3 - q1), q3 + Kf * (q3 - q1)
                with np.errstate(invalid="ignore"):
                    flag = (~np.isnan(t)) & ((t < lo) | (t > hi))
                rows.loc[idx, col] = flag.astype(int)

    flag_outliers(["intensity_AU_per_px", "integrated_AU", "NEF", "NEF_pct", "nuclear_fraction_pct"])

    def vals(g, key):
        return g.loc[g["outlier_" + key] == 0, key] if EX else g[key]

    # absolute calibration: median integrated intensity of reference strains vs entered copy numbers
    copies, loc = setup.get("copies", {}), setup.get("localization", {})
    CAL = {}
    use = rows[use_mask]
    for ch in ("GFP", "RFP"):
        refs = []
        for p in PROT_ORDER:
            rr = use[(use["role"] == "reference") & (use["protein"] == p) & (use["channel"] == ch)]
            if rr.empty:
                continue
            cp = copies.get(p)
            refs.append({
                "protein": p, "strain": rr["strain"].iloc[0], "loc": loc.get(p, ""),
                "wells": " ".join(sorted(rr["well"].unique())), "n": len(rr),
                "nSat": int(((rows["role"] == "reference") & (rows["protein"] == p) & (rows["channel"] == ch)
                             & (rows["saturated"] == 1)).sum()),
                "medI": median(vals(rr, "intensity_AU_per_px")), "medInt": median(vals(rr, "integrated_AU")),
                "copies": float(cp) if cp not in (None, "") and float(cp) > 0 else None, "pred": np.nan,
            })
        pts = [r for r in refs if r["copies"] and r["medInt"] > 0]
        s, fit = np.nan, None
        if pts:
            x = np.array([r["copies"] for r in pts]); y = np.array([r["medInt"] for r in pts])
            s = float((x * y).sum() / (x ** 2).sum()) if opts["calib_mode"] == "lin0" else float(np.exp(np.mean(np.log(y / x))))
            if len(pts) >= 2:
                X, Y = np.log10(x), np.log10(y)
                b = float(((X - X.mean()) * (Y - Y.mean())).sum() / ((X - X.mean()) ** 2).sum())
                a0 = float(Y.mean() - b * X.mean())
                ssr = float(((Y - (a0 + b * X)) ** 2).sum()); sst = float(((Y - Y.mean()) ** 2).sum())
                fit = {"slope": b, "intercept": a0, "r2": 1 - ssr / sst if sst > 0 else np.nan}
            for r in refs:
                r["pred"] = r["medInt"] / s
        CAL[ch] = {"refs": refs, "s": s, "fit": fit, "n": len(pts)}

    # molecules: samples carry the synthetic FP, divide by its brightness relative to mNG / mSc
    B = setup.get("brightness") or {"GFP": 1, "RFP": 1}
    sample = rows["role"] == "sample"
    bf = np.where(sample, rows["channel"].map(lambda ch: float(B.get(ch) or 1)), 1.0)
    rows["brightness_factor"] = bf
    svec = rows["channel"].map(lambda ch: CAL[ch]["s"]).to_numpy(float) * bf
    ok = np.isfinite(svec) & (svec > 0)
    rows.loc[ok, "molecules"] = rows.loc[ok, "integrated_AU"] / svec[ok]
    vol = rows["volume_fL"].astype(float)
    rows["conc_uM"] = np.where(ok & (vol > 0), rows["molecules"] / (AVOGADRO_PER_FL_UM * vol), np.nan)
    flag_outliers(["molecules", "conc_uM"])
    use = rows[use_mask]

    def summarize(df, keys):
        out = []
        for _, g in df.groupby(keys, sort=False):
            r0 = g.iloc[0]
            nefv = _fin(vals(g, "NEF"))
            wm = []
            for w, gw in g.groupby("well", sort=True):
                wm.append({"well": w, "I": median(vals(gw, "intensity_AU_per_px")), "A": median(vals(gw, "integrated_AU")),
                           "mol": median(vals(gw, "molecules")), "uM": median(vals(gw, "conc_uM")),
                           "NEF": median(vals(gw, "NEF")), "NEF_pct": median(vals(gw, "NEF_pct")),
                           "nuclear_fraction_pct": median(vals(gw, "nuclear_fraction_pct"))})
            nf = vals(g, "nuclear_fraction_pct")
            out.append({
                "strain": r0["strain"], "role": r0["role"], "channel": r0["channel"], "protein": r0["protein"],
                "wells": " ".join(sorted(g["well"].unique())), "n_wells": g["well"].nunique(),
                "n_images": (g["well"] + "_" + g["position"].astype(str)).nunique(), "n_cells": len(g),
                "n_expressing": int(g["expressing"].sum()),
                "n_outliers_expression": int(g["outlier_intensity_AU_per_px"].sum()), "n_outliers_NEF": int(g["outlier_NEF"].sum()),
                "median_intensity_AU_per_px": median(vals(g, "intensity_AU_per_px")),
                "mean_intensity_AU_per_px": mean(vals(g, "intensity_AU_per_px")),
                "sd_intensity_AU_per_px": sd(vals(g, "intensity_AU_per_px")),
                "median_integrated_AU": median(vals(g, "integrated_AU")),
                "median_molecules_per_cell": median(vals(g, "molecules")), "mean_molecules_per_cell": mean(vals(g, "molecules")),
                "median_conc_uM": median(vals(g, "conc_uM")),
                "median_NEF": median(nefv), "NEF_q25": quant(nefv, .25), "NEF_q75": quant(nefv, .75), "n_NEF": int(nefv.size),
                "median_NEF_pct": median(vals(g, "NEF_pct")), "median_nuclear_fraction_pct": median(nf),
                "nuclear_fraction_pct_q25": quant(nf, .25), "nuclear_fraction_pct_q75": quant(nf, .75),
                "pct_distinct_nucleus": 100 * g["nucleus_distinct"].astype(bool).mean(),
                "median_volume_fL": median(g["volume_fL"]),
                "replicate_mean_of_well_medians_molecules": mean([x["mol"] for x in wm]),
                "replicate_sd_of_well_medians_molecules": sd([x["mol"] for x in wm]),
                "replicate_mean_of_well_medians_NEF": mean([x["NEF"] for x in wm]),
                "replicate_sd_of_well_medians_NEF": sd([x["NEF"] for x in wm]),
                "_well_medians": wm,
            })
        df_out = pd.DataFrame(out)
        if df_out.empty:
            return df_out
        df_out["_o1"] = df_out["role"].map(lambda r: ROLE_ORDER.get(r, 9))
        df_out["_o2"] = [PROT_ORDER.index(p) if (r == "reference" and p in PROT_ORDER) else 0
                         for r, p in zip(df_out["role"], df_out["protein"])]
        df_out = df_out.sort_values(["_o1", "_o2", "channel", "strain", "wells"]).drop(columns=["_o1", "_o2"])
        return df_out.reset_index(drop=True)

    return {"AF": AF, "rows": rows, "use": use, "CAL": CAL,
            "strains": summarize(use, ["strain", "channel"]), "wells": summarize(use, ["well", "channel"])}
