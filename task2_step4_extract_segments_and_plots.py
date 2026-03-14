from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_PATH = BASE_DIR / "data" / "processed" / "INX_2015_2024_with_returns_vol.csv"
TOP_STABLE_PATH = BASE_DIR / "outputs" / "task2" / "top_stable_windows.csv"
TOP_UNSTABLE_PATH = BASE_DIR / "outputs" / "task2" / "top_unstable_windows.csv"

SEG_DIR = BASE_DIR / "data" / "segments"
OUT_DIR = BASE_DIR / "outputs" / "task2"
SEG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_all():
    df = pd.read_csv(PROCESSED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    stable = pd.read_csv(TOP_STABLE_PATH)
    unstable = pd.read_csv(TOP_UNSTABLE_PATH)
    stable["start_date"] = pd.to_datetime(stable["start_date"])
    stable["end_date"] = pd.to_datetime(stable["end_date"])
    unstable["start_date"] = pd.to_datetime(unstable["start_date"])
    unstable["end_date"] = pd.to_datetime(unstable["end_date"])
    return df, stable, unstable


def extract_segment(df, start_date, end_date):
    seg = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
    seg = seg.reset_index(drop=True)

    # 区间内标准化（用于后续小波/比较）
    mu = seg["close"].mean()
    sd = seg["close"].std(ddof=0) if seg["close"].std(ddof=0) != 0 else 1.0
    seg["close_z"] = (seg["close"] - mu) / sd
    return seg


def save_segment(seg, name):
    start = seg["date"].iloc[0].strftime("%Y%m%d")
    end = seg["date"].iloc[-1].strftime("%Y%m%d")
    path = SEG_DIR / f"{name}_{start}_{end}.csv"
    seg.to_csv(path, index=False)
    return path


def plot_compare(segments, value_col, title, ylabel, save_path):
    fig = plt.figure()
    for label, seg in segments.items():
        plt.plot(seg["date"], seg[value_col], label=label)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    df, top_stable, top_unstable = load_all()

    segments = {}

    # stable 1/2
    for i in range(len(top_stable)):
        s = top_stable.iloc[i]
        seg = extract_segment(df, s["start_date"], s["end_date"])
        label = f"stable_{i+1}"
        path = save_segment(seg, label)
        segments[label] = seg
        print(label, "saved:", path, "len=", len(seg))

    # unstable 1/2
    for i in range(len(top_unstable)):
        s = top_unstable.iloc[i]
        seg = extract_segment(df, s["start_date"], s["end_date"])
        label = f"unstable_{i+1}"
        path = save_segment(seg, label)
        segments[label] = seg
        print(label, "saved:", path, "len=", len(seg))

    # 证据图：价格
    plot_compare(
        segments,
        value_col="close",
        title="Price (Close) in Selected Stable/Unstable Windows",
        ylabel="Close",
        save_path=OUT_DIR / "segments_price_compare.png",
    )

    # 证据图：波动率
    plot_compare(
        segments,
        value_col="volatility",
        title="Volatility in Selected Stable/Unstable Windows",
        ylabel="Volatility",
        save_path=OUT_DIR / "segments_vol_compare.png",
    )

    print("Figures saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
