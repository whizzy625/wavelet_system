from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from wavelet_system import wavelet_denoise, wavelet_trend


BASE_DIR = Path(__file__).resolve().parent


def pick_one_segment_file() -> Path:
    seg_dir = BASE_DIR / "data" / "segments"
    files = sorted(seg_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No segment CSV found in {seg_dir}. Run Task2 Step 2.4 first.")
    return files[0]


def ema(x: np.ndarray, span: int = 20) -> np.ndarray:
    # 用 pandas 的 ewm 实现 EMA
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def smoothness_metric(x: np.ndarray) -> float:
    # 越小越平滑：一阶差分的方差
    dx = np.diff(x)
    return float(np.var(dx))


def main():
    seg_path = pick_one_segment_file()
    df = pd.read_csv(seg_path)
    df["date"] = pd.to_datetime(df["date"])

    # 我们对 close_z 做处理（Task2 已经生成）
    if "close_z" not in df.columns:
        raise ValueError("close_z not found in segment CSV. Please re-run Step 2.4 extraction.")

    x = df["close_z"].to_numpy()

    # Wavelet
    den = wavelet_denoise(x, wavelet="db4", level=None, mode="soft")
    tr = wavelet_trend(x, wavelet="db4", level=None)

    # Baseline: EMA
    ema20 = ema(x, span=20)

    # 打印最小指标（先让你看到输出）
    print("Segment file:", seg_path.name)
    print("Length:", len(x))
    print("Smoothness (lower is smoother):")
    print("  original:", smoothness_metric(x))
    print("  wavelet_denoise:", smoothness_metric(den))
    print("  wavelet_trend:", smoothness_metric(tr))
    print("  ema20:", smoothness_metric(ema20))

    # 画图输出
    out_dir = BASE_DIR / "outputs" / "task3"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure()
    plt.plot(df["date"], x, label="original (close_z)")
    plt.plot(df["date"], den, label="wavelet_denoise")
    plt.plot(df["date"], tr, label="wavelet_trend")
    plt.plot(df["date"], ema20, label="EMA(20)")
    plt.title(f"Segment: {seg_path.stem}")
    plt.xlabel("Date")
    plt.ylabel("Normalized Close (z)")
    plt.legend()
    plt.tight_layout()

    out_path = out_dir / f"{seg_path.stem}_compare.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print("Figure saved to:", out_path)


if __name__ == "__main__":
    main()
