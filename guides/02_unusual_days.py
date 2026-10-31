"""Which days in a tilt record look unusual?

Scores every day of a stable tilt record three ways and lists the five most unusual
days by each:

1. Baseline: a rolling z-score. How far the day's mean tilt sits from the previous
   seven days' means, in units of their spread.
2. TimesFM 2.5: forecast the day's 24 hours from the 720 hours before it; the score is
   the forecast's mean absolute error. A day the model did not expect scores high.
3. Chronos-2, zero-shot, scored the same way (median of its forecast).

The data is ASENSE00000005 on its longest gap-free stretch of hourly records (May to
July 2026). It is a stationary unit, so there is no known damage to find: the guide
shows what each method flags and how far they agree, not which one is right.

Models: google/timesfm-2.5-200m-transformers (revision 5a9806b9) and amazon/chronos-2
(revision 29ec3766), both Apache-2.0 as stated on their Hugging Face model cards.

Result (run of 2026-10-31, 35 days from 2026-06-26 to 07-30, 43 s for both models on
MPS): the two models agree almost completely. Their daily scores correlate at 0.97 and
they pick the same five days (1, 2, 3, 6 and 27 July). The z-score agrees on two of
them, 1 and 27 July, and also flags 25, 26 and 28 July.

What to conclude: the methods see different things. The models flag days whose shape
they did not expect, such as 1 July, when the tilt broke from its daily cycle; the
z-score flags days whose level moved, such as the drift of 25 to 28 July, which the
models followed because it built up slowly. On a stationary unit none of these is
damage. Use the models for "the day looked wrong" and the z-score for "the level moved".
"""
import time

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from transformers import TimesFm2_5ModelForPrediction

from _data import hourly_tilt, longest_run

CONTEXT, DAY = 720, 24
AXIS = "theta_deg"

run = longest_run(hourly_tilt(), "2026-04-08", "2026-07-30")
y = run[AXIS].to_numpy()
# Days that start at midnight and have a full 720-hour context before them.
starts = [i for i in range(CONTEXT, len(run) - DAY + 1) if run.index[i].hour == 0]
days = [run.index[i].date() for i in starts]
actual = np.stack([y[i : i + DAY] for i in starts])
contexts = np.stack([y[i - CONTEXT : i] for i in starts])
print(f"{len(days)} days scored, {days[0]} to {days[-1]}")

# 1. Rolling z-score of the daily mean against the previous seven days.
daily = pd.Series(y, index=run.index).resample("1D").mean()
prev = daily.shift(1).rolling(7)
z = ((daily - prev.mean()) / prev.std()).abs()
z_score = np.array([z.get(pd.Timestamp(d), np.nan) for d in days])

device = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()

# 2. TimesFM: all days in one batch.
tfm = TimesFm2_5ModelForPrediction.from_pretrained("google/timesfm-2.5-200m-transformers", torch_dtype=torch.float32).to(device).eval()
with torch.no_grad():
    out = tfm(past_values=torch.tensor(contexts, dtype=torch.float32, device=device))
tfm_pred = out.mean_predictions[:, :DAY].cpu().numpy()
tfm_score = np.abs(tfm_pred - actual).mean(axis=1)
del tfm

# 3. Chronos-2 zero-shot, one day at a time.
chronos = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device, torch_dtype=torch.float32)
chr_pred = []
for c in contexts:
    q, _ = chronos.predict_quantiles(torch.tensor(c, dtype=torch.float32).reshape(1, 1, -1), prediction_length=DAY, quantile_levels=[0.5])
    chr_pred.append(q[0][0, :, 0].cpu().numpy())
chr_score = np.abs(np.stack(chr_pred) - actual).mean(axis=1)
seconds = time.time() - t0

scores = pd.DataFrame({"z_score": z_score, "timesfm_mae_mdeg": 1000 * tfm_score, "chronos2_mae_mdeg": 1000 * chr_score}, index=days)
top = {col: set(scores[col].nlargest(5).index) for col in scores}
for col in scores:
    print(f"\nFive most unusual days by {col}:")
    print(scores.loc[scores[col].nlargest(5).index].round(3).to_string())
both = top["timesfm_mae_mdeg"] & top["chronos2_mae_mdeg"]
print(f"\nDays in the top five of both models: {[str(d) for d in sorted(both)] or 'none'}")
print(f"Days in the top five of all three: {[str(d) for d in sorted(both & top['z_score'])] or 'none'}")
print(f"Correlation of the two models' daily scores: {np.corrcoef(tfm_score, chr_score)[0, 1]:.2f}")
print(f"Both models, load and {len(days)} forecasts each: {seconds:.0f} s on {device}.")
scores.round(4).to_csv("plots/02_unusual_days_scores.csv", index_label="day")
