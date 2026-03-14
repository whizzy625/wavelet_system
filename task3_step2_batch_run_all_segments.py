from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from wavelet_system import wavelet_denoise, wavelet_trend

BASE_DIR = Path(__file__).resolve().parent


def ema(x: np.ndarray, span: int = 20) -> np.ndarray:
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def smoothness_metric(x: np.ndarray) -> float:
    dx = np.diff(x)
    return float(np.var(dx))


def corr_metric(x: np.ndarray, y: np.ndarray) -> float:
    # 皮尔逊相关系数
    if len(x) != len(y):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def lag_metric(x: np.ndarray, y: np.ndarray, max_lag: int = 10) -> int:
    """
    估计 y 相对 x 的滞后（单位：天）
    返回使相关性最大时的 lag（正数表示 y 滞后于 x）
    """
    best_lag = 0
    best_corr = -1e9
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            xx = x[-lag:]
            yy = y[:len(xx)]
        elif lag > 0:
            xx = x[:-lag]
            yy = y[lag:]
        else:
            xx = x
            yy = y
        c = corr_metric(xx, yy)
        if np.isnan(c):
            continue
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return int(best_lag)


def process_one(seg_path: Path, wavelet="db4", mode="soft", ema_span=20):
    df = pd.read_csv(seg_path)
    df["date"] = pd.to_datetime(df["date"])

    if "close_z" not in df.columns:
        raise ValueError(f"close_z not found in {seg_path.name}. Re-run Task2 Step 2.4.")

    x = df["close_z"].to_numpy()

    den = wavelet_denoise(x, wavelet=wavelet, level=None, mode=mode)
    tr = wavelet_trend(x, wavelet=wavelet, level=None)
    e = ema(x, span=ema_span)

    metrics = {
        "segment": seg_path.stem,
        "n": len(x),

        "smooth_original": smoothness_metric(x),
        "smooth_wavelet_denoise": smoothness_metric(den),
        "smooth_wavelet_trend": smoothness_metric(tr),
        "smooth_ema": smoothness_metric(e),

        "corr_wavelet_denoise": corr_metric(x, den),
        "corr_wavelet_trend": corr_metric(x, tr),
        "corr_ema": corr_metric(x, e),

        "lag_wavelet_denoise": lag_metric(x, den, max_lag=10),
        "lag_wavelet_trend": lag_metric(x, tr, max_lag=10),
        "lag_ema": lag_metric(x, e, max_lag=10),
    }

    return df, x, den, tr, e, metrics


def save_plot(df, x, den, tr, e, title, out_path: Path):
    fig = plt.figure()
    plt.plot(df["date"], x, label="original (close_z)")
    plt.plot(df["date"], den, label="wavelet_denoise")
    plt.plot(df["date"], tr, label="wavelet_trend")
    plt.plot(df["date"], e, label="EMA(20)")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Normalized Close (z)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    seg_dir = BASE_DIR / "data" / "segments"
    files = sorted(seg_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No segment CSV found in {seg_dir}.")

    out_dir = BASE_DIR / "outputs" / "task3"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    for seg_path in files:
        df, x, den, tr, e, metrics = process_one(seg_path)
        all_metrics.append(metrics)

        fig_path = out_dir / f"{seg_path.stem}_compare.png"
        save_plot(df, x, den, tr, e, title=seg_path.stem, out_path=fig_path)

        print("Done:", seg_path.name, "| fig:", fig_path.name)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = out_dir / "metrics_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print("\nSaved metrics to:", metrics_path)
    print(metrics_df[[
        "segment",
        "smooth_wavelet_denoise", "smooth_ema",
        "corr_wavelet_denoise", "corr_ema",
        "lag_wavelet_denoise", "lag_ema"
    ]])


if __name__ == "__main__":
    main()
