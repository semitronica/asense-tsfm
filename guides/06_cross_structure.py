"""Does a model trained on one structure forecast another?

Status: outline. The data loading below runs; the model part is not written yet.

Question: fine-tune on one installation's record, then forecast a different one. Does
that beat running the model zero-shot on the second one?

Data: ASENSE00000005 was re-mounted several times, so its stable stretches between
re-mountings stand in for two installations: train on the longest gap-free run of the
first mounting (only 426 hours, 27 Nov to 15 Dec 2025, because that mounting's records
have gaps) and test on the run from 26 May to 30 July 2026 (1,567 hours). Both are the
same sensor on a bench, so this tests the method only, and 426 training hours is short.

Plan: TOTO refit, from the cross-building source script (renamed cross-structure);
baseline: TOTO zero-shot on the test stretch, plus same hour yesterday. MAE over 96 h.
"""
from _data import hourly_tilt, longest_run


def stretches():
    df = hourly_tilt()
    return longest_run(df, "2025-08-29", "2026-02-15"), longest_run(df, "2026-04-08", "2026-07-30")


if __name__ == "__main__":
    train, test = stretches()
    for name, s in (("train", train), ("test", test)):
        print(f"{name}: {s.index[0]} to {s.index[-1]}, {len(s)} hours, mean theta {s['theta_deg'].mean():.4f}°")
