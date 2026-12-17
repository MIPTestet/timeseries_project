import csv

from .data import LENGTHS, REFERENCE_LENGTH, order_for, sample
from .metrics import adjust, counts, detection_delays, f1, intervals


K_VALUES = range(0, 101, 10)


def run(repeats=50):
    orders = {length: order_for(length) for length in LENGTHS}
    rows = []
    for seed in range(repeats):
        _, labels, alarms = sample(seed)
        for length, idx in orders.items():
            y = labels[idx]
            events = intervals(y)
            grid = K_VALUES if length == REFERENCE_LENGTH else (0, 100)
            for model, original in alarms.items():
                raw = original[idx]
                tp, fp, fn = counts(y, raw)
                assert (tp, fp, fn) == counts(labels, original)
                delays = detection_delays(events, raw)
                for k in grid:
                    pred = adjust(y, raw, k)
                    rows.append(dict(
                        seed=seed, model=model, L=length, K=k,
                        events=len(events), detected=len(delays),
                        delay_sum=sum(delays), raw_tp=tp, raw_fp=fp, raw_fn=fn,
                        hit_rate=len(delays) / len(events), f1=f1(y, pred)
                    ))
    return rows


def save(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
