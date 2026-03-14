import numpy as np

def smoothness(x: np.ndarray) -> float:
    dx = np.diff(x)
    return float(np.var(dx))

def correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) != len(y):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def lag(x: np.ndarray, y: np.ndarray, max_lag: int = 10) -> int:
    best_lag = 0
    best_corr = -1e9
    for l in range(-max_lag, max_lag + 1):
        if l < 0:
            xx = x[-l:]
            yy = y[:len(xx)]
        elif l > 0:
            xx = x[:-l]
            yy = y[l:]
        else:
            xx = x
            yy = y
        if len(xx) < 10:
            continue
        c = np.corrcoef(xx, yy)[0, 1]
        if np.isnan(c):
            continue
        if c > best_corr:
            best_corr = c
            best_lag = l
    return int(best_lag)
