import os
import shutil
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from tsib_simuflex.tsib.weather.testreferenceyear import (
    readTRYnew, targetdaterange, resampletoindex, _parse_latlon_from_file,
)

COLS = ["GHI", "DNI", "DHI"]
_cache = {}   # one cache per worker process


def _weather_for(filepath, year, freq):
    key = (filepath, year, freq)
    if key not in _cache:
        lat, lon = _parse_latlon_from_file(os.path.basename(filepath))
        w = readTRYnew(filepath, lat, lon, year=year)
        _cache[key] = resampletoindex(w[["T"] + COLS], targetdaterange(w, freq))
    return _cache[key]


def add_irradiance(src, dst, try_files):
    """Returns (status, source path, error). Never raises, so one bad file doesn't stop the run."""
    try:
        src, dst = Path(src), Path(dst)
        if dst.exists():
            return "skipped", src, None
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".h5.tmp")

        with pd.HDFStore(src, mode="r") as store:
            ts = store["timeseries"]
            params = store["params"]
        if set(COLS) <= set(ts.columns):
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return "copied", src, None

        p = params.iloc[0]
        name = PureWindowsPath(p["weatherFilepath"]).name
        if name not in try_files:
            raise FileNotFoundError(f"{name}.dat is not in TRY_DIR")
        w = _weather_for(try_files[name], int(p["resolved_year"]), p["freq"])

        if not ts.index.equals(w.index):
            raise ValueError("time index does not match")
        if not np.allclose(ts["T"].to_numpy(), w["T"].to_numpy(), atol=1e-3):
            raise ValueError("temperature does not match the TRY file")

        ts[COLS] = w[COLS].astype("float32")

        with pd.HDFStore(tmp, mode="w", complevel=5, complib="blosc:zstd") as store:
            store.put("timeseries", ts, format="table")
            store.put("params", params, format="table")
        os.replace(tmp, dst)
        return "done", src, None
    except Exception as e:
        return "failed", Path(src), str(e)