"""Which vibration records look odd?

Each Asense vibration record is a burst of accelerometer packets (x, y and z
interleaved, at the sampling rate `odr` the record states). This guide takes the first
512 samples of each record, per axis, and scores every record three ways:

1. Baseline A, RMS: how far the record's RMS (about its mean) sits from the typical
   record, as a robust z-score (median and median absolute deviation).
2. Baseline B, FFT peak: the frequency of the largest spectral peak, kept below half
   the record's own sampling rate; a record scores when its peak leaves the band most
   records share.
3. MOMENT, zero-shot: the model reconstructs each 512-sample window; the score is the
   reconstruction error. A shape the model has trouble rebuilding scores high.

The data is ASENSE00000005, a stationary unit, so most records are the sensor's noise
floor and there is no known event to find; the guide shows what each method flags.

Model: AutonLab/MOMENT-1-small (revision 411e2882), MIT licence as stated on its Hugging
Face model card. The momentfm package pins an older transformers, so this guide has its
own environment: `uv run --with-requirements ../requirements-moment.txt python 04_odd_vibration.py`.

Result (run of 2026-10-31; 5,465 records at 50 Hz; MOMENT took 45 s on MPS): the three
methods flag different records. Their top-20 lists share at most one record.

- RMS flags a handful of records thousands of noise-floor spreads above the typical
  0.11-0.12 mg, for example 2026-02-23 15:26 and 2025-12-18 19:09: short bursts, most
  likely the unit being handled.
- The FFT peak is no help here: on a noise floor the largest bin lands anywhere,
  often next to the Nyquist frequency, so its "oddest" records are just noise.
- MOMENT ranks first a record on 2026-03-04 18:40, the day the tilt record shows the
  unit being re-mounted, then a spread of records in the summer.

What to conclude: on a quiet unit, an RMS threshold already catches knocks, and a
spectral-peak rule only means something once a structure has a real mode to track.
MOMENT adds a third view, records whose shape is unusual even when their level is
not, and here its top record lines up with a known event. Treat its list as records to
look at, not as alarms.
"""
import time

import duckdb
import numpy as np
import torch
from momentfm import MOMENTPipeline

from _data import files

WINDOW, GAP_MS = 512, 10_000

packets = duckdb.sql(f"""
    select time, odr, scale, axyz from read_parquet({files("acc")!r})
    where time > 1.6e12 and odr > 0 order by time
""").fetchall()

# A new record starts where packets are more than GAP_MS apart.
records, cur, last = [], [], None
for t, odr, scale, axyz in packets:
    if last is not None and t - last > GAP_MS:
        records.append(cur)
        cur = []
    cur.append((t, odr, scale, axyz))
    last = t
records.append(cur)

windows, meta = [], []
for rec in records:
    samples = np.concatenate([np.asarray(p[3], dtype=np.float64) * p[2] * 2**-15 for p in rec])  # g
    xyz = samples[: len(samples) // 3 * 3].reshape(-1, 3).T
    if xyz.shape[1] < WINDOW:
        continue
    w = xyz[:, :WINDOW]
    windows.append(w - w.mean(axis=1, keepdims=True))
    meta.append((rec[0][0], rec[0][1]))
X = np.stack(windows)                     # (records, 3 axes, 512)
starts = np.array([m[0] for m in meta])
odr = np.array([m[1] for m in meta], dtype=float)
print(f"{len(records)} records, {len(X)} with at least {WINDOW} samples per axis; sampling rates: {sorted(set(odr))} Hz")

# Baseline A: robust z-score of the RMS, worst axis.
rms = np.sqrt((X**2).mean(axis=2)) * 1000                       # mg
med, mad = np.median(rms, axis=0), np.median(np.abs(rms - np.median(rms, axis=0)), axis=0) * 1.4826
rms_score = np.max((rms - med) / mad, axis=1)

# Baseline B: largest spectral peak per axis, bin 0 left out, below odr / 2.
spec = np.abs(np.fft.rfft(X, axis=2))[:, :, 1:]
freqs = np.fft.rfftfreq(WINDOW)[1:]                             # cycles per sample
peak_f = freqs[np.argmax(spec, axis=2)] * odr[:, None]          # Hz, always < odr / 2
band = np.median(peak_f, axis=0)
fft_score = np.max(np.abs(peak_f - band) / (odr[:, None] / 2), axis=1)

# MOMENT: reconstruction error per record, axes as channels.
device = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
model = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "reconstruction"})
model.init()
model.to(device).eval()
scale = X.std(axis=2, keepdims=True) + 1e-12                    # each window to unit spread
errs = []
with torch.no_grad():
    for i in range(0, len(X), 64):
        xb = torch.tensor(X[i : i + 64] / scale[i : i + 64], dtype=torch.float32, device=device)
        mask = torch.ones(xb.shape[0], WINDOW, dtype=torch.long, device=device)
        rec = model(x_enc=xb, input_mask=mask).reconstruction
        errs.append(((rec - xb) ** 2).mean(dim=(1, 2)).cpu().numpy())
moment_score = np.concatenate(errs)
seconds = time.time() - t0


def top(score, n=5):
    idx = np.argsort(score)[::-1][:n]
    return [(str(np.datetime64(int(starts[i]), "ms"))[:19], round(float(score[i]), 3)) for i in idx]


for name, s in [("RMS z-score", rms_score), ("FFT peak shift (share of Nyquist)", fft_score), ("MOMENT reconstruction error", moment_score)]:
    print(f"\nFive oddest records by {name}:")
    for when, v in top(s):
        print(f"  {when}  {v}")
sets = {k: set(np.argsort(s)[::-1][:20]) for k, s in [("rms", rms_score), ("fft", fft_score), ("moment", moment_score)]}
print(f"\nOverlap of the top 20: MOMENT and RMS {len(sets['moment'] & sets['rms'])}, MOMENT and FFT {len(sets['moment'] & sets['fft'])}, RMS and FFT {len(sets['rms'] & sets['fft'])}")
print(f"Median RMS per axis (mg): {np.round(med, 3).tolist()}. MOMENT on {len(X)} records: {seconds:.0f} s on {device}.")
