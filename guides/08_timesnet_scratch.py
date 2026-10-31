"""Does a small model trained from scratch match a fine-tuned foundation model?

Status: outline. The data loading below runs; the model part is not written yet.

Question: on the same record as guide 3, train TimesNet from nothing and compare it
with Chronos-2, zero-shot and fine-tuned.

Data: ASENSE00000005, the same stretch and split as guide 3 (May to July 2026; the last
96 hours held out).

Plan: TimesNet from the Time-Series-Library code (as in the timesnet source script,
seq2seq, context 512, horizon 96), trained on random windows of the training hours;
compare with guide 3's numbers: same hour yesterday 0.395, Chronos-2 zero-shot 0.445,
Chronos-2 fine-tuned 1.093 (thousandths of a degree). Check the library's licence.
"""
from _data import hourly_tilt, longest_run

CONTEXT, HORIZON = 512, 96


def split():
    y = longest_run(hourly_tilt(), "2026-04-08", "2026-07-30")["theta_deg"].to_numpy()
    return y[:-HORIZON], y[-HORIZON:]


if __name__ == "__main__":
    train, test = split()
    print(f"train {len(train)} hours, test {len(test)} hours (same split as guide 3)")
