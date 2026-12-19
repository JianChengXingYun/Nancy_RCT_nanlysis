"""Local locations for restricted trial data and analysis outputs."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NANCY_DATA_DIR", ROOT / "data"))
OUTPUT = Path(os.environ.get("NANCY_OUTPUT_DIR", ROOT / "analysis" / "results"))
MI = Path(os.environ.get("NANCY_MI_DIR", OUTPUT / "mice"))
FIGURES = Path(os.environ.get("NANCY_FIGURES_DIR", ROOT / "figures"))

def all_missing_clinical_ids(raw):
    """Identify the Nancy participant with no observed clinical item responses."""
    import pandas as pd
    cols = [f"{t}_{scale}{i}" for t in ("T0","T1","T2")
            for scale,n in (("PHQ",9),("GAD",7)) for i in range(1,n+1)]
    missing = raw[cols].apply(pd.to_numeric, errors="coerce").isna().all(axis=1)
    return set(raw.loc[raw["组别"].eq("tnx") & missing, "账号"].astype(str))
