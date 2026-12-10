"""Copy the results of a local Cellpose batch into streamlit_app/data (run on the analysis PC).

    python tools/export_results.py [path/to/analysis_app_cellpose/results]

Writes data/cells.csv.gz (per-cell table), data/images.json (per-image info), data/setup.json
(plate map, copy numbers, exclusions) and data/qc.zip (segmentation QC images, downscaled).
"""
import io, json, os, sys, zipfile
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "analysis_app_cellpose", "results")
out = os.path.join(HERE, "data")
os.makedirs(out, exist_ok=True)

d = json.load(open(os.path.join(src, "cells.json"), encoding="utf-8"))
pd.DataFrame(d["cells"]).to_csv(os.path.join(out, "cells.csv.gz"), index=False, compression="gzip")
json.dump(d["images"], open(os.path.join(out, "images.json"), "w", encoding="utf-8"), indent=1)
setup = json.load(open(os.path.join(src, "setup.json"), encoding="utf-8-sig"))
json.dump(setup, open(os.path.join(out, "setup.json"), "w", encoding="utf-8"), indent=1)

qc = os.path.join(src, "qc")
with zipfile.ZipFile(os.path.join(out, "qc.zip"), "w", zipfile.ZIP_STORED) as z:
    for f in sorted(os.listdir(qc)):
        if f.lower().endswith(".jpg"):
            im = Image.open(os.path.join(qc, f)).convert("RGB")
            im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
            b = io.BytesIO(); im.save(b, "JPEG", quality=60)
            z.writestr(f, b.getvalue())
print("cells", len(d["cells"]), "images", len(d["images"]))
for f in sorted(os.listdir(out)):
    print(f, round(os.path.getsize(os.path.join(out, f)) / 1e6, 2), "MB")
