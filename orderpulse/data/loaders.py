"""Typed DataFrame loaders and chunked generator utilities."""

from collections.abc import Iterator
from pathlib import Path
import pandas as pd

def load_orders_base(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df.replace({"NaN": pd.NA, "nan": pd.NA, "": pd.NA, "None": pd.NA})

def iter_ping_chunks(path: Path, chunk_size: int = 50_000) -> Iterator[pd.DataFrame]:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for start in range(0, len(df), chunk_size):
            yield df.iloc[start : start + chunk_size].copy()
    else:
        for chunk in pd.read_csv(path, chunksize=chunk_size):
            yield chunk
