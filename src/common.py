"""Shared helpers: config, paths, and config-aware caching of stage outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SOURCES = ["A", "B", "C"]
VARIANTS = ["pop", "popavg", "shuffled"]


def load_config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--seed", type=int, default=None, help="override config seed")
    p.add_argument("--force", action="store_true", help="redo even if cached")
    return p


def digest(*parts):
    """Stable hash of JSON-able settings and pandas objects."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (pd.Series, pd.DataFrame)):
            h.update(pd.util.hash_pandas_object(p, index=False).values.tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _stamp(name):
    return OUT / "stamps" / f"{name}.txt"


def is_done(name, key, *paths):
    """True if stage `name` last finished with the same key and its files exist."""
    s = _stamp(name)
    return s.exists() and s.read_text() == key and all(Path(p).exists() for p in paths)


def mark_done(name, key):
    _stamp(name).parent.mkdir(parents=True, exist_ok=True)
    _stamp(name).write_text(key)


def write_parquet(df, path):
    """Write atomically so an interrupted run never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
