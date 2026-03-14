from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_PATH = BASE_DIR / "data" / "processed" / "INX_2015_2024_with_returns_vol.csv"
OUT_DIR = BASE_DIR / "outputs" / "task2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_df():
    df = pd.read_csv(PROCESSED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def window_scores(df, q30, q70, seg_len=120):
    """
    Slide a window of seg_len over the series, compute:
      - stable_hit: fraction of days vol <= q30
      - unstable_hit: fraction of days vol >= q70
      - mean_vol: mean volatility in window
    Return a table with one row per window.
    """
    vol = df["volatility"].values
    dates = df["date"].values

    rows = []
    for start in range(0, len(df) - seg_len + 1):
        end = start + seg_len
        w = vol[start:end]
        if np.isnan(w).any():
            continue

        mean_vol = float(np.mean(w))
        stable_hit = float(np.mean(w <= q30))
        unstable_hit = float(np.mean(w >= q70))

        rows.append({
            "start_idx": start,
            "end_idx": end - 1,
            "start_date": pd.to_datetime(dates[start]),
            "end_date": pd.to_datetime(dates[end - 1]),
            "mean_volatility": mean_vol,
            "stable_hit": stable_hit,
            "unstable_hit": unstable_hit,
        })

    return pd.DataFrame(rows)


def pick_top_windows(win_df, kind="unstable", topk=2, min_gap=60):
    """
    Pick top windows by score, ensure picked windows are not too overlapping.
    min_gap: minimum index distance between selected windows' start_idx
    """
    if win_df.empty:
        return win_df

    # normalize mean_volatility for scoring (0..1)
    mv = win_df["mean_volatility"]
    mv_norm = (mv - mv.min()) / (mv.max() - mv.min() + 1e-12)
    win_df = win_df.copy()
    win_df["mv_norm"] = mv_norm

    if kind == "unstable":
        # prioritize high-hit + high-mean
        win_df["score"] = 0.7 * win_df["unstable_hit"] + 0.3 * win_df["mv_norm"]
        win_df = win_df.sort_values("score", ascending=False)
    else:
        # prioritize high stable-hit + low-mean
        win_df["score"] = 0.7 * win_df["stable_hit"] + 0.3 * (1 - win_df["mv_norm"])
        win_df = win_df.sort_values("score", ascending=False)

    selected = []
    for _, row in win_df.iterrows():
        if len(selected) >= topk:
            break
        if all(abs(row["start_idx"] - s["start_idx"]) >= min_gap for s in selected):
            selected.append(row.to_dict())

    return pd.DataFrame(selected)


def main():
    df = load_df()
    vol = df["volatility"].dropna()
    q30 = vol.quantile(0.30)
    q70 = vol.quantile(0.70)

    seg_len = 120
    win_df = window_scores(df, q30, q70, seg_len=seg_len)
    win_df.to_csv(OUT_DIR / "window_scores.csv", index=False)

    top_unstable = pick_top_windows(win_df, kind="unstable", topk=2, min_gap=120)
    top_stable = pick_top_windows(win_df, kind="stable", topk=2, min_gap=120)

    print("\nTop Stable Windows (len=120):")
    print(top_stable[["start_date", "end_date", "stable_hit", "mean_volatility", "score"]])

    print("\nTop Unstable Windows (len=120):")
    print(top_unstable[["start_date", "end_date", "unstable_hit", "mean_volatility", "score"]])

    top_stable.to_csv(OUT_DIR / "top_stable_windows.csv", index=False)
    top_unstable.to_csv(OUT_DIR / "top_unstable_windows.csv", index=False)
    print("\nSaved:")
    print(" ", OUT_DIR / "top_stable_windows.csv")
    print(" ", OUT_DIR / "top_unstable_windows.csv")


if __name__ == "__main__":
    main()
