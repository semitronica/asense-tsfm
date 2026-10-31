"""Can a foundation model forecast a sensor's tilt from temperature?

Tilt follows temperature: walls and towers lean a little as they warm. This guide
forecasts the next 128 hours of tilt three ways and compares them on the same hours:

1. Baseline: a straight-line fit of tilt on temperature, applied to the future
   temperature (taken as known, as if from a weather forecast).
2. TimesFM 2.5 alone, from the past tilt only.
3. TimesFM 2.5 with temperature as a covariate: the line from (1) explains what it can,
   and TimesFM forecasts what is left (the residual).

The data is ASENSE00000005, a stationary reference unit, on its longest gap-free stretch
of hourly records between two re-mountings (April to July 2026). Its tilt changes by
thousandths of a degree, close to the sensor's resolution, so this is a test of method,
not of a moving structure. The result is reported whatever it is.

Model: google/timesfm-2.5-200m-transformers (revision 5a9806b9), licence Apache-2.0 as
stated on its Hugging Face model card. Run locally in float32 on Apple Silicon (MPS)
or CPU.

Result on 2026-07-25 to 07-30 (run of 2026-10-31, 41 s on an M-series Mac, MPS),
mean absolute error over 128 h in thousandths of a degree of theta:

    last day's mean, no model        0.915
    line on temperature (baseline)   0.231
    TimesFM 2.5, tilt only           0.739
    TimesFM 2.5 + temperature        0.289

What to conclude: here temperature explains the tilt, and the plain line on
temperature is the best forecast. TimesFM on the tilt alone beats doing nothing but
misses the temperature swings; given the temperature line it comes close, but adding
it on top of the line makes the forecast slightly worse, because what the line leaves
is mostly sensor noise. A model earns its place on structures whose tilt has more than
a temperature response, which this reference unit does not have.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import TimesFm2_5ModelForPrediction

from _data import hourly_tilt, longest_run, mae

CONTEXT, HORIZON = 720, 128
CHECKPOINT = "google/timesfm-2.5-200m-transformers"
AXIS = "theta_deg"

run = longest_run(hourly_tilt(), "2026-04-08", "2026-07-30")
print(f"Longest gap-free stretch: {run.index[0]} to {run.index[-1]}, {len(run)} hours")
if len(run) < CONTEXT + HORIZON:
    raise SystemExit(f"Need {CONTEXT + HORIZON} hours, have {len(run)}.")
win = run.iloc[-(CONTEXT + HORIZON):]
y, temp = win[AXIS].to_numpy(), win["temp_c"].to_numpy()
y_ctx, y_true = y[:CONTEXT], y[CONTEXT:]

# 1. Baseline: tilt = k * temperature + b, fitted on the context.
k, b = np.polyfit(temp[:CONTEXT], y_ctx, 1)
baseline = k * temp[CONTEXT:] + b

device = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
model = TimesFm2_5ModelForPrediction.from_pretrained(CHECKPOINT, torch_dtype=torch.float32).to(device).eval()


def forecast(series: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        out = model(past_values=torch.tensor(series, dtype=torch.float32, device=device).unsqueeze(0))
    return out.mean_predictions[0, :HORIZON].cpu().numpy()


# 2. TimesFM on the tilt alone. 3. TimesFM on what the temperature line leaves over.
alone = forecast(y_ctx)
with_temp = baseline + forecast(y_ctx - (k * temp[:CONTEXT] + b))
seconds = time.time() - t0

mean_only = np.full(HORIZON, y_ctx[-24:].mean())
rows = [("Last day's mean (no model)", mean_only), ("Line on temperature (baseline)", baseline),
        ("TimesFM 2.5, tilt only", alone), ("TimesFM 2.5 + temperature", with_temp)]
print(f"\nMean absolute error over the next {HORIZON} h, in thousandths of a degree ({AXIS}):")
for name, pred in rows:
    print(f"  {name:<32} {1000 * mae(pred, y_true):.3f}")
print(f"\nTilt moves {1000 * k:+.3f} thousandths of a degree per °C. Model load and two forecasts: {seconds:.0f} s on {device}.")

fig, ax = plt.subplots(figsize=(11, 4.5))
hours = np.arange(-120, HORIZON)
ax.plot(hours, 1000 * y[CONTEXT - 120:], color="black", lw=1, label="measured")
for (name, pred), c in zip(rows[1:], ["tab:orange", "tab:green", "tab:blue"]):
    ax.plot(np.arange(HORIZON), 1000 * pred, color=c, lw=1.4, ls="--", label=name)
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("hours from the forecast start")
ax.set_ylabel(f"{AXIS.split('_')[0]} (thousandths of a degree)")
ax.set_title("ASENSE00000005: tilt forecast from temperature")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig("plots/01_tilt_from_temperature.png", dpi=130)
print("Plot: plots/01_tilt_from_temperature.png")
