import pandas as pd
import numpy as np

def ema(x: np.ndarray, span: int = 20) -> np.ndarray:
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()

def moving_average(x: np.ndarray, window: int = 20) -> np.ndarray:
    return pd.Series(x).rolling(window=window).mean().to_numpy()
