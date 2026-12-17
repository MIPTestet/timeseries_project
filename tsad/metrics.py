import numpy as np


def counts(y, alarm):
    tp = np.count_nonzero(y & alarm)
    fp = np.count_nonzero(~y & alarm)
    fn = np.count_nonzero(y & ~alarm)
    return tp, fp, fn


def f1(y, alarm):
    tp, fp, fn = counts(y, alarm)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def intervals(y):
    jumps = np.diff(y.astype(int), prepend=0, append=0)
    return list(zip(np.flatnonzero(jumps == 1), np.flatnonzero(jumps == -1)))


def adjust(y, alarm, k=0):
    if not 0 <= k <= 100:
        raise ValueError("K должен быть от 0 до 100")
    result = alarm.copy()
    for start, end in intervals(y):
        hits = np.count_nonzero(alarm[start:end])
        if 100 * hits > k * (end - start):
            result[start:end] = True
    return result


def detection_delays(events, alarm):
    delays = []
    for start, end in events:
        segment = alarm[start:end]
        if segment.any():
            delays.append(int(segment.argmax()))
    return delays
