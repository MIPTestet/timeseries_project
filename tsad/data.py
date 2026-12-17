import numpy as np


NORMAL = 95_000
ANOMALOUS = 5_000
LENGTHS = (1, 10, 50, 100, 250, 500, 1000)
REFERENCE_LENGTH = 500
P = 0.01
THRESHOLD = 2.33


def sample(seed):
    rng = np.random.default_rng(seed)
    labels = np.arange(NORMAL + ANOMALOUS) >= NORMAL
    signal = rng.normal(size=len(labels)) + 3 * labels
    alarms = {
        "random": rng.random(len(labels)) > 1 - P,
        "threshold": signal > THRESHOLD,
    }
    return signal, labels, alarms


def order_for(length):
    if length <= 0 or ANOMALOUS % length:
        raise ValueError("Длина сбоя должна делить число аномальных точек")
    events = ANOMALOUS // length
    normal = np.arange(NORMAL).reshape(events, -1)
    fault = np.arange(NORMAL, NORMAL + ANOMALOUS).reshape(events, length)
    return np.column_stack((normal, fault)).ravel()
