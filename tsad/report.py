import numpy as np

from .data import LENGTHS, NORMAL, P, REFERENCE_LENGTH
from .experiment import K_VALUES


def values(rows, model, length, k, field="f1"):
    return np.array([r[field] for r in rows
                     if (r["model"], r["L"], r["K"]) == (model, length, k)])


def report(rows):
    print("    L   P по формуле   Доля найденных   F1 исходный   F1 с PA")
    for length in LENGTHS:
        q = 1 - (1 - P) ** length
        rate = values(rows, "random", length, 0, "hit_rate").mean()
        base = values(rows, "random", length, 100).mean()
        pa = values(rows, "random", length, 0).mean()
        print(f"{length:5} {q:14.3%} {rate:16.3%} {base:13.4f} {pa:9.4f}")

    print(f"\nL = {REFERENCE_LENGTH}")
    print("  K     Случайный    Пороговый")
    for k in K_VALUES:
        random_f1 = values(rows, "random", REFERENCE_LENGTH, k).mean()
        threshold_f1 = values(rows, "threshold", REFERENCE_LENGTH, k).mean()
        print(f"{k:3}% {random_f1:12.4f} {threshold_f1:12.4f}")

    print("\nДетектор      Найдено   Задержка, шагов    FP / 1000")
    for model in ("random", "threshold"):
        selected = [r for r in rows if r["model"] == model
                    and r["L"] == REFERENCE_LENGTH and r["K"] == 100]
        found = sum(r["detected"] for r in selected)
        total = sum(r["events"] for r in selected)
        delay = sum(r["delay_sum"] for r in selected) / found if found else np.nan
        fp_rate = 1000 * sum(r["raw_fp"] for r in selected) / (NORMAL * len(selected))
        print(f"{model:10} {found:5}/{total} {delay:16.2f} {fp_rate:12.2f}")
