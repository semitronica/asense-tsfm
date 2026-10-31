# asense-tsfm

Guides to running and fine-tuning time-series foundation models on Asense sensor data, each answering one question and comparing the model with a simple baseline. Every result is reported as it came out, including when the baseline wins.

Everything runs locally, on Apple Silicon (MPS) or CPU. Checkpoints are downloaded from Hugging Face on first use and are not part of this repo.

## The data

The guides run on the public export of one reference sensor, ASENSE00000005 (one Parquet folder per table). Point them at it:

```sh
export ASENSE_DATA=/path/to/asense-dataset/data
```

Without `ASENSE_DATA`, the guides look for `../asense-dataset/data` next to this repo. ASENSE00000005 is a stationary unit: its tilt and temperature records are real, but its tilt only changes by thousandths of a degree and was re-mounted several times, so the guides work on its longest stable stretches and say what that data can and cannot show.

## Run

```sh
cd guides
uv run --with-requirements ../requirements.txt python 01_tilt_from_temperature.py
```

Each guide prints its errors and run time and saves a plot in `guides/plots/`.

## Guides

| Guide | Question | Model | Result on ASENSE00000005 |
|---|---|---|---|
| `01_tilt_from_temperature.py` | Can a foundation model forecast a sensor's tilt from temperature? | TimesFM 2.5 with temperature as a covariate | The straight line on temperature wins (MAE 0.23 vs 0.29 thousandths of a degree) |
| `02_unusual_days.py` | Which days in a tilt record look unusual? | TimesFM 2.5 and Chronos-2 forecast error, against a rolling z-score | The two models agree (r = 0.97, same top five); the z-score shares two of their days and flags slow level drifts they miss |
| `03_finetune_chronos.py` | Does fine-tuning Chronos-2 on your own sensor make its forecasts better? | Chronos-2 LoRA fine-tune, against zero-shot and same hour yesterday | No: fine-tuned MAE 1.09 vs zero-shot 0.45 and same hour yesterday 0.40 (thousandths of a degree); the record is too short and quiet |
| `04_odd_vibration.py` | Which vibration records look odd? | MOMENT reconstruction error, against an RMS z-score and an FFT peak shift | The methods flag different records; RMS catches knocks, the FFT peak means nothing on a noise floor, MOMENT's top record falls on the day the unit was re-mounted |
| `05_tilt_chain.py` | Can one model learn a whole tilt chain at once? | TOTO multivariate fine-tune | Outline: data loading only; uses simulated demo data, since one device is not a chain |
| `06_cross_structure.py` | Does a model trained on one structure forecast another? | TOTO refit | Outline: data loading only; two mountings of ASENSE00000005 stand in for two structures |
| `07_noise_tomorrow.py` | Can a model forecast tomorrow's noise levels? | Chronos-2 and TOTO 2 zero-shot | Outline: needs an Environmental Sensor export |
| `08_timesnet_scratch.py` | Does a small model trained from scratch match a fine-tuned one? | TimesNet | Outline: data loading only, same split as guide 3 |

## Notebooks

`notebooks/` holds each guide as a Jupyter notebook, with its question as the title, generated from the scripts:

```sh
uv run --no-project --with nbformat python scripts/make_notebooks.py
```

Each notebook moves into `guides/` first, so it finds the data helper and writes its plots there. The notebooks are checked to compile but not re-run on every change, because the models take minutes to load and train; the results quoted in each guide come from running its script.

## Licence

See `LICENSE`. Each model keeps its own licence, as stated on its model card and recorded in its guide:

| Model | Checkpoint | Licence |
|---|---|---|
| TimesFM 2.5 | `google/timesfm-2.5-200m-transformers` | Apache-2.0 |
| Chronos-2 | `amazon/chronos-2` | Apache-2.0 |
| MOMENT | `AutonLab/MOMENT-1-small` | MIT |
