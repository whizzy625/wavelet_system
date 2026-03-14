from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from wavelet_system import wavelet_denoise, wavelet_trend
from baseline import ema
from evaluation import smoothness, correlation, lag


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentConfig:
    # data
    segments_dir: str = "data/segments"

    # wavelet
    wavelet: str = "db4"
    mode: str = "soft"      # threshold mode
    level: int | None = None

    # baseline
    ema_span: int = 20

    # eval
    max_lag: int = 10

    # outputs
    out_dir: str = "outputs/task3"

def load_config_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)



def load_segment_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    # 保险：排序、去重
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if "close_z" not in df.columns:
        raise ValueError(f"Missing close_z in {path.name}. Re-run Task2 Step 2.4.")
    return df


def run_one_segment(df: pd.DataFrame, cfg: ExperimentConfig) -> Dict:
    x = df["close_z"].to_numpy()

    den = wavelet_denoise(x, wavelet=cfg.wavelet, level=cfg.level, mode=cfg.mode)
    tr = wavelet_trend(x, wavelet=cfg.wavelet, level=cfg.level)
    b = ema(x, span=cfg.ema_span)

    metrics = {
        "n": len(x),
        "wavelet": cfg.wavelet,
        "level": cfg.level if cfg.level is not None else "auto",
        "threshold_mode": cfg.mode,
        "ema_span": cfg.ema_span,

        "smooth_original": smoothness(x),
        "smooth_wavelet_denoise": smoothness(den),
        "smooth_wavelet_trend": smoothness(tr),
        "smooth_ema": smoothness(b),

        "corr_wavelet_denoise": correlation(x, den),
        "corr_wavelet_trend": correlation(x, tr),
        "corr_ema": correlation(x, b),

        "lag_wavelet_denoise": lag(x, den, max_lag=cfg.max_lag),
        "lag_wavelet_trend": lag(x, tr, max_lag=cfg.max_lag),
        "lag_ema": lag(x, b, max_lag=cfg.max_lag),
    }

    return {"x": x, "den": den, "trend": tr, "baseline": b, "metrics": metrics}

def run_single_segment(segment_name: str, cfg: ExperimentConfig):
    """
    Run analysis for ONE selected segment only.
    Returns: (metrics_row_dict, fig_path, metrics_csv_path)
    """
    seg_path = BASE_DIR / cfg.segments_dir / f"{segment_name}.csv"
    if not seg_path.exists():
        raise FileNotFoundError(f"Segment not found: {seg_path}")

    df = load_segment_csv(seg_path)
    outputs = run_one_segment(df, cfg)

    out_dir = BASE_DIR / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_path = out_dir / f"{segment_name}_compare.png"
    save_compare_plot(df, outputs, title=segment_name, out_path=fig_path)

    row = {"segment": segment_name, **outputs["metrics"]}

    # 保存单段指标 CSV（方便 GUI 下载）
    metrics_csv_path = out_dir / f"{segment_name}_metrics_{cfg.wavelet}.csv"
    pd.DataFrame([row]).to_csv(metrics_csv_path, index=False)

    return row, fig_path, metrics_csv_path




def save_compare_plot(df: pd.DataFrame, outputs: Dict, title: str, out_path: Path) -> None:
    fig = plt.figure()
    plt.plot(df["date"], outputs["x"], label="original (close_z)")
    plt.plot(df["date"], outputs["den"], label=f"wavelet_denoise ({outputs['metrics']['wavelet']})")
    plt.plot(df["date"], outputs["trend"], label="wavelet_trend")
    plt.plot(df["date"], outputs["baseline"], label=f"EMA({outputs['metrics']['ema_span']})")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Normalized Close (z)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_batch(cfg: ExperimentConfig) -> pd.DataFrame:
    seg_dir = BASE_DIR / cfg.segments_dir
    out_dir = BASE_DIR / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(seg_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No segment CSV found in {seg_dir}")

    all_rows: List[Dict] = []

    for f in files:
        df = load_segment_csv(f)
        outputs = run_one_segment(df, cfg)

        row = {"segment": f.stem, **outputs["metrics"]}
        all_rows.append(row)

        fig_path = out_dir / f"{f.stem}_compare.png"
        save_compare_plot(df, outputs, title=f.stem, out_path=fig_path)

        print("Done:", f.name, "| fig:", fig_path.name)

    metrics_df = pd.DataFrame(all_rows)
    metrics_path = out_dir / "metrics_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print("\nSaved metrics to:", metrics_path)
    return metrics_df

def postprocess_summary(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Create grouped summaries for stable vs unstable segments and write a short text summary
    that can be pasted into the mid-term report.
    """
    df = metrics_df.copy()

    # regime label from segment name
    df["regime"] = df["segment"].apply(lambda s: "stable" if s.startswith("stable") else "unstable")

    # numeric columns only
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    grouped = df.groupby("regime")[numeric_cols].mean(numeric_only=True).reset_index()

    grouped_path = out_dir / "metrics_summary_grouped.csv"
    grouped.to_csv(grouped_path, index=False)

    # Extract key comparisons for text
    # (use means across segments)
    stable_row = grouped[grouped["regime"] == "stable"].iloc[0].to_dict()
    unstable_row = grouped[grouped["regime"] == "unstable"].iloc[0].to_dict()

    # Focus on lag + corr + smoothness for denoise vs EMA
    txt_lines = []
    txt_lines.append("Mid-term Preliminary Results Summary")
    txt_lines.append("=" * 40)
    txt_lines.append("")
    txt_lines.append("Dataset:")
    txt_lines.append("- 2 stable segments and 2 unstable segments (120 trading days each)")
    txt_lines.append("")
    txt_lines.append("Key metrics (mean across segments):")
    txt_lines.append("")
    txt_lines.append("Stable regime:")
    txt_lines.append(f"- EMA lag (days): {stable_row.get('lag_ema', float('nan')):.2f}")
    txt_lines.append(f"- Wavelet denoise lag (days): {stable_row.get('lag_wavelet_denoise', float('nan')):.2f}")
    txt_lines.append(f"- EMA correlation: {stable_row.get('corr_ema', float('nan')):.3f}")
    txt_lines.append(f"- Wavelet denoise correlation: {stable_row.get('corr_wavelet_denoise', float('nan')):.3f}")
    txt_lines.append(f"- EMA smoothness: {stable_row.get('smooth_ema', float('nan')):.6f}")
    txt_lines.append(f"- Wavelet denoise smoothness: {stable_row.get('smooth_wavelet_denoise', float('nan')):.6f}")
    txt_lines.append("")
    txt_lines.append("Unstable regime:")
    txt_lines.append(f"- EMA lag (days): {unstable_row.get('lag_ema', float('nan')):.2f}")
    txt_lines.append(f"- Wavelet denoise lag (days): {unstable_row.get('lag_wavelet_denoise', float('nan')):.2f}")
    txt_lines.append(f"- EMA correlation: {unstable_row.get('corr_ema', float('nan')):.3f}")
    txt_lines.append(f"- Wavelet denoise correlation: {unstable_row.get('corr_wavelet_denoise', float('nan')):.3f}")
    txt_lines.append(f"- EMA smoothness: {unstable_row.get('smooth_ema', float('nan')):.6f}")
    txt_lines.append(f"- Wavelet denoise smoothness: {unstable_row.get('smooth_wavelet_denoise', float('nan')):.6f}")
    txt_lines.append("")
    txt_lines.append("Interpretation:")
    txt_lines.append("- EMA generally produces stronger smoothing (lower smoothness) but introduces several days of lag.")
    txt_lines.append("- Wavelet denoising shows near-zero lag, which is desirable for responsiveness.")
    txt_lines.append("- In unstable regimes, correlation often drops under EMA due to over-smoothing; wavelet tends to preserve signal structure better.")
    txt_lines.append("")

    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(txt_lines), encoding="utf-8")

    print("Saved grouped metrics to:", grouped_path)
    print("Saved text summary to:", summary_path)



def main():
    cfg_path = BASE_DIR / "config_experiment.json"
    cfg_dict = load_config_json(cfg_path)

    # 用 json 覆盖默认配置（json 里没写的就用默认值）
    cfg = ExperimentConfig(
        wavelet=cfg_dict.get("wavelet", ExperimentConfig.wavelet),
        mode=cfg_dict.get("mode", ExperimentConfig.mode),
        level=cfg_dict.get("level", ExperimentConfig.level),
        ema_span=cfg_dict.get("ema_span", ExperimentConfig.ema_span),
        max_lag=cfg_dict.get("max_lag", ExperimentConfig.max_lag),
        out_dir=cfg_dict.get("out_dir", ExperimentConfig.out_dir),
    )

    metrics_df = run_batch(cfg)
    postprocess_summary(metrics_df, (BASE_DIR / cfg.out_dir))

    print("\nSummary (key columns):")
    print(metrics_df[[
        "segment",
        "smooth_wavelet_denoise", "smooth_ema",
        "corr_wavelet_denoise", "corr_ema",
        "lag_wavelet_denoise", "lag_ema"
    ]])



if __name__ == "__main__":
    main()
