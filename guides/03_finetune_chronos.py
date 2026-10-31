"""Does fine-tuning Chronos-2 on your own sensor make its forecasts better?

Forecasts the last 96 hours of a tilt record three ways and compares them:

1. Baseline: seasonal naive, each hour equal to the same hour the day before.
2. Chronos-2 zero-shot, from the 512 hours before.
3. Chronos-2 after LoRA fine-tuning on every earlier hour of the same record (random
   512 + 96 hour windows drawn from it), then the same forecast.

LoRA trains a few small extra matrices instead of the whole model, so it runs on a
laptop. Float32 is kept on Apple Silicon: in lower precision the LoRA updates can
underflow. The adapter is written to guides/adapters/ and is not committed.

The data is ASENSE00000005 on its longest gap-free stretch of hourly records (May to
July 2026): about 1,500 hours, little for fine-tuning, and a stationary unit, so the
guide tests whether fine-tuning helps at all on a small, quiet record.

Model: amazon/chronos-2 (revision 29ec3766), Apache-2.0 as stated on its model card.

Result (run of 2026-10-31; 1,000 LoRA steps in 6.8 min on MPS), mean absolute error
over the last 96 h in thousandths of a degree of theta:

    same hour yesterday (baseline)   0.395
    Chronos-2 zero-shot              0.445
    Chronos-2 LoRA fine-tuned        1.093

What to conclude: on this record fine-tuning made Chronos-2 worse, and the simplest
forecast was the best. About 1,400 hours of a tilt that moves by thousandths of a
degree, mostly sensor noise, is too little and too quiet to teach the model anything;
1,000 steps over it overfit. Fine-tuning is worth trying on longer records of a
structure that really moves, with a held-out stretch to stop training early.

A note on the code: fit() returns the model in training mode, so call
`.model.eval()` before forecasting. Otherwise dropout stays on, and on Apple Silicon
the attention layer refuses to run with dropout.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from chronos import BaseChronosPipeline

from _data import hourly_tilt, longest_run, mae

CONTEXT, HORIZON, STEPS = 512, 96, 1000
AXIS = "theta_deg"

run = longest_run(hourly_tilt(), "2026-04-08", "2026-07-30")
y = run[AXIS].to_numpy().astype(np.float32)
train, ctx, truth = y[:-HORIZON], y[-(CONTEXT + HORIZON):-HORIZON], y[-HORIZON:]
print(f"{len(y)} hours: fine-tune on the first {len(train)}, forecast the last {HORIZON}")

device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device, dtype=torch.float32)


def forecast(p) -> np.ndarray:
    with torch.no_grad():
        q, _ = p.predict_quantiles(torch.tensor(ctx).reshape(1, 1, -1), prediction_length=HORIZON, quantile_levels=[0.5])
    return q[0][0, :, 0].cpu().numpy()


naive = y[-HORIZON - 24:-24]
zero_shot = forecast(pipe)

t0 = time.time()
tuned = pipe.fit(inputs=train.reshape(1, 1, -1), prediction_length=HORIZON, finetune_mode="lora", context_length=CONTEXT,
                 learning_rate=1e-4, num_steps=STEPS, batch_size=16, output_dir="adapters/03_chronos2_lora")
minutes = (time.time() - t0) / 60
tuned.model.eval()   # fit() leaves the model in training mode, with dropout on
fine_tuned = forecast(tuned)

rows = [("Same hour yesterday (baseline)", naive), ("Chronos-2 zero-shot", zero_shot), ("Chronos-2 LoRA fine-tuned", fine_tuned)]
print(f"\nMean absolute error over the last {HORIZON} h, thousandths of a degree ({AXIS}):")
for name, pred in rows:
    print(f"  {name:<32} {1000 * mae(pred, truth):.3f}")
print(f"\nFine-tuning: {STEPS} steps in {minutes:.1f} min on {device}.")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(np.arange(-120, HORIZON), 1000 * y[-(HORIZON + 120):], color="black", lw=1, label="measured")
for (name, pred), c in zip(rows, ["tab:orange", "tab:green", "tab:blue"]):
    ax.plot(np.arange(HORIZON), 1000 * pred, color=c, lw=1.4, ls="--", label=name)
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("hours from the forecast start")
ax.set_ylabel("theta (thousandths of a degree)")
ax.set_title("ASENSE00000005: Chronos-2 before and after fine-tuning")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("plots/03_finetune_chronos.png", dpi=130)
print("Plot: plots/03_finetune_chronos.png")
