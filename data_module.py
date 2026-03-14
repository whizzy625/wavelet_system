from pathlib import Path
from dataclasses import dataclass
import pandas as pd
import akshare as ak

# 项目根目录（就是当前文件所在目录）
BASE_DIR = Path(__file__).resolve().parent


@dataclass
class DataConfig:
    symbol: str = ".INX"
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"


def get_cache_path(cfg: DataConfig) -> Path:
    data_dir = BASE_DIR / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    filename = f"INX_2015_2024.csv"
    return data_dir / filename


def download_data(symbol: str):
    df = ak.stock_us_daily(symbol=symbol)
    df = df[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df


def filter_date(df, start, end):
    mask = (df["date"] >= start) & (df["date"] <= end)
    return df.loc[mask].copy()


def get_or_create_data(cfg: DataConfig):
    path = get_cache_path(cfg)

    if path.exists():
        print("Loading cached data...")
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"])
        return df

    print("Downloading data from Akshare...")
    df = download_data(cfg.symbol)
    df = filter_date(df, cfg.start_date, cfg.end_date)

    df.to_csv(path, index=False)
    print("Saved to:", path)

    return df
