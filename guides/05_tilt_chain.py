"""Can one model learn a whole tilt chain at once?

Status: outline. The data loading below runs; the model part is not written yet.

Question: several tilt sensors on one structure move together. Does a multivariate
model that sees all of them forecast each better than one model per sensor?

Data: this needs several devices on one structure, and ASENSE00000005 is a single
unit. The guide therefore uses SIMULATED demo data: the three arch-bridge points of the
Asense GIS demo (hourly tilt from asense-clarity-amplify's public/demo/gis/sites.json,
made by a generator, not measured). Results on it say nothing about a real bridge.

Plan: TOTO 1.0 multivariate fine-tune (from the toto_ampds_multivariate_ft source
script), all three points as variates; baseline: the same model run on each point
alone. Compare MAE per point over a 96-hour horizon. Check TOTO's licence on its model
card before publishing results.
"""
import json
import os
from pathlib import Path

import pandas as pd

SITES = Path(os.environ.get("ASENSE_DEMO_SITES", Path(__file__).resolve().parents[3]
                            / "WebstormProjects/asense/asense-clarity-amplify/public/demo/gis/sites.json"))
POINTS = ["ASENSE90000101", "ASENSE90000102", "ASENSE90000103"]


def chain() -> pd.DataFrame:
    """Hourly tilt (degrees, x axis) of the three simulated bridge points, one column each."""
    sites = json.loads(SITES.read_text())
    cols = {}
    for d in sites["devices"]:
        if d["id"] in POINTS:
            cols[d["name"]] = pd.Series(d["series"]["tiltX"], index=pd.to_datetime(d["series"]["t"], unit="ms"))
    return pd.DataFrame(cols)


if __name__ == "__main__":
    df = chain()
    print(f"Simulated demo chain: {df.shape[1]} points, {len(df)} hours, {df.index[0]} to {df.index[-1]}")
    print(df.corr().round(3))
