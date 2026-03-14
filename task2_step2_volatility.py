# task2_step2_volatility.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_module import DataConfig, get_cache_path


BASE_DIR = Path(__file__).resolve().parent


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def compute_log_return(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_close"] = np.log(out["close"])
    out["log_return"] = out["log_close"].diff()
    return out


def compute_rolling_volatility(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = df.copy()
    out["volatility"] = out["log_return"].rolling(window=window).std()
    return out


def plot_volatility_overview(df: pd.DataFrame, window: int, save_path: Path) -> None:
    # 只画 volatility，不画 close，作为“选段证据图”
    fig = plt.figure()
    plt.plot(df["date"], df["volatility"])
    plt.title(f"Rolling Volatility of Log Returns (window={window})")
    plt.xlabel("Date")
    plt.ylabel("Volatility (rolling std)")
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    cfg = DataConfig()
    raw_path = get_cache_path(cfg)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data not found: {raw_path}. Run Step 2.1 first.")

    df = pd.read_csv(raw_path)
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)

    window = 20
    df = compute_log_return(df)
    df = compute_rolling_volatility(df, window=window)

    # 输出分位数（为 Step 2.3 做准备）
    vol = df["volatility"].dropna()
    q30 = vol.quantile(0.30)
    q70 = vol.quantile(0.70)

    # 保存带指标的数据（后面选段直接用它）
    out_dir = BASE_DIR / "data" / "processed"
    ensure_dir(out_dir)
    processed_path = out_dir / "INX_2015_2024_with_returns_vol.csv"
    df.to_csv(processed_path, index=False)

    # 保存“证据图”
    fig_dir = BASE_DIR / "outputs" / "task2"
    ensure_dir(fig_dir)
    fig_path = fig_dir / "volatility_overview.png"
    plot_volatility_overview(df, window=window, save_path=fig_path)

    print("Processed saved to:", processed_path)
    print("Figure saved to:", fig_path)
    print("Rows:", len(df))
    print("Date range:", df["date"].min(), "->", df["date"].max())
    print("Volatility quantiles (computed on non-NaN volatility):")
    print("  q30:", float(q30))
    print("  q70:", float(q70))


if __name__ == "__main__":
    main()
