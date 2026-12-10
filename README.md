# G1-SynBio microscopy results viewer

Streamlit app showing absolute expression level and nuclear enrichment factor (NEF) per yeast strain,
from fluorescence microscopy (GFP / RFP) segmented with Cellpose.

The raw ND2 images (about 4 GB) are **not** in this repository. They are processed on the lab PC with the local
analysis app (`analysis_app_cellpose`). This repository only holds its per-cell results:

| file | content |
|---|---|
| `data/cells.csv.gz` | one row per cell: area, volume, background-subtracted GFP/RFP/BFP mean, nucleus and cytoplasm intensities, saturation |
| `data/setup.json` | plate map (strain, role, channel per well), copy numbers, brightness factors, excluded images |
| `data/images.json` | per-image info: cell counts (Cellpose and classical cross-check), QC flags |
| `data/qc.zip` | segmentation QC images (outlines on brightfield, nucleus/ring on fluorescence) |

The statistics (autofluorescence, NEF, calibration, molecules/cell, µM, outliers, summaries) are computed in
`analysis.py`, a port of the local app's calculations, so they update when the sidebar options change.

## Run locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Update the data after a new batch run
On the analysis PC:

    python tools/export_results.py ..\analysis_app_cellpose\results

Then upload the four files in `data/` again (they replace the old ones).
