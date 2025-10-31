
# tools/aux_tools.py — helper tools for merging auxiliary CSVs into train/test
from __future__ import annotations
import os
import pandas as pd

PREFERRED_KEYS = ["date", "store_nbr", "family", "item_nbr"]

def _safe_read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names (strip spaces)
    df.columns = [str(c).strip() for c in df.columns]
    return df

def LoadAuxCSV(params):
    """
    Load a single auxiliary CSV file.
    params: {"path": "data/holidays.csv"}
    """
    path = params["path"]
    return _safe_read_csv(path)

def MergeAux(params):
    """
    Merge one or multiple auxiliary CSV files into a main dataframe.
    params: {"df": <DataFrame>, "aux_paths": [list of paths], "prefix": True}
    Strategy:
      - For each aux file, detect overlapping join keys with priority PREFERRED_KEYS.
      - If overlap is empty, skip the file.
      - Left-join on detected keys.
      - To avoid column collisions, add prefix based on filename (except join keys).
    """
    df = params["df"].copy()
    aux_paths = params.get("aux_paths", [])
    add_prefix = params.get("prefix", True)

    if isinstance(aux_paths, str):
        aux_paths = [aux_paths]

    # ensure string columns unified
    df.columns = [str(c).strip() for c in df.columns]

    for p in aux_paths:
        if not p or (isinstance(p, float) and pd.isna(p)):
            continue
        if not os.path.exists(p):
            continue
        aux = _safe_read_csv(p)
        # infer join keys
        join_keys = [k for k in PREFERRED_KEYS if k in df.columns and k in aux.columns]
        if not join_keys:
            # fallback: any shared columns intersection (but avoid joining on target "sales" and synthetic cols)
            shared = [c for c in aux.columns if c in df.columns and c not in ["sales", "id"]]
            # keep only up to 3 keys to reduce accidental cartesian
            join_keys = shared[:3]
        if not join_keys:
            # nothing to join
            continue

        # add filename prefix to aux non-key columns to avoid collisions
        if add_prefix:
            stem = os.path.splitext(os.path.basename(p))[0]
            rename_map = {c: f"{stem}__{c}" for c in aux.columns if c not in join_keys}
            aux = aux.rename(columns=rename_map)

        # drop duplicate columns (keep left)
        dup_cols = [c for c in aux.columns if c in df.columns and c not in join_keys]
        if dup_cols:
            aux = aux.drop(columns=dup_cols)

        df = df.merge(aux, on=join_keys, how="left")

    return df

def ListAuxCandidates(params):
    """
    List auxiliary CSVs under a folder, excluding train/test and outputs.
    params: {"folder": "data"}
    """
    folder = params.get("folder", "data")
    files = []
    if os.path.isdir(folder):
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".csv"):
                continue
            if fn in ("train.csv", "test.csv") or fn.startswith("submission"):
                continue
            # skip outputs folder content
            if fn == "outputs":
                continue
            files.append(os.path.join(folder, fn))
    files.sort()
    return {"paths": files}
