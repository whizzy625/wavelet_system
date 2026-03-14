import pandas as pd
from pathlib import Path

from experiment_runner import ExperimentConfig, run_batch, BASE_DIR

# 要比较的小波
wavelets = ["db4", "sym4", "coif1"]

all_results = []

for w in wavelets:
    print("\n==========================")
    print("Running wavelet:", w)
    print("==========================")

    cfg = ExperimentConfig(
        wavelet=w,
        mode="soft",
        level=None,
        ema_span=20,
        max_lag=10,
        out_dir="outputs/task3"
    )

    metrics_df = run_batch(cfg)

    # 加一列标记小波类型
    metrics_df["wavelet"] = w

    all_results.append(metrics_df)

# 合并所有结果
final_df = pd.concat(all_results, ignore_index=True)

# 保存总对比表
output_path = BASE_DIR / "outputs" / "task3" / "wavelet_comparison.csv"
final_df.to_csv(output_path, index=False)

print("\nAll wavelets finished.")
print("Saved comparison to:", output_path)
