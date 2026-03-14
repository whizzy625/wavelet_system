from pathlib import Path
import gradio as gr

from experiment_runner import ExperimentConfig, run_single_segment, BASE_DIR


def list_segments():
    seg_dir = BASE_DIR / "data" / "segments"
    files = sorted(seg_dir.glob("*.csv"))
    return [f.stem for f in files]


def run_gui(selected_wavelet: str, selected_segment: str, ema_span: int):
    print("\n[GUI] Run clicked")
    print("[GUI] wavelet =", selected_wavelet, "| segment =", selected_segment, "| ema_span =", ema_span)

    cfg = ExperimentConfig(
        wavelet=selected_wavelet,
        mode="soft",
        level=None,
        ema_span=ema_span,
        max_lag=10,
        out_dir="outputs/task3"
    )

    try:
        row, fig_path, metrics_csv_path = run_single_segment(selected_segment, cfg)
    except Exception as e:
        print("[GUI] ERROR:", e)
        return None, f"运行失败：{e}", None, None

    print("[GUI] Done. Figure:", fig_path)
    print("[GUI] Done. Metrics CSV:", metrics_csv_path)
    print("[GUI] Metrics:", "corr_wavelet=", row["corr_wavelet_denoise"], "lag_wavelet=", row["lag_wavelet_denoise"])

    summary = []
    summary.append(f"选择的小波：{selected_wavelet}")
    summary.append(f"选择的时间段：{selected_segment}")
    summary.append("")
    summary.append("核心指标：")
    summary.append(f"- 小波去噪相关性 corr：{row['corr_wavelet_denoise']:.4f}（越接近1越保真）")
    summary.append(f"- EMA相关性 corr：{row['corr_ema']:.4f}")
    summary.append(f"- 小波去噪滞后 lag：{row['lag_wavelet_denoise']} 天（越接近0越好）")
    summary.append(f"- EMA滞后 lag：{row['lag_ema']} 天")
    summary.append(f"- 小波去噪平滑度 smooth：{row['smooth_wavelet_denoise']:.6f}（越小越平滑）")
    summary.append(f"- EMA平滑度 smooth：{row['smooth_ema']:.6f}")

    # gr.File 需要返回文件路径（字符串）
    return str(fig_path), "\n".join(summary), str(fig_path), str(metrics_csv_path)


with gr.Blocks() as demo:
    gr.Markdown("# 小波分析股票系统（Gradio GUI）")
    gr.Markdown("选择小波 + 选择时间段，然后点击运行分析。下方可以下载图和指标CSV。")

    with gr.Row():
        wavelet_dropdown = gr.Dropdown(
            choices=["db4", "sym4", "coif1"],
            value="db4",
            label="选择小波类型"
        )
        segment_dropdown = gr.Dropdown(
            choices=list_segments(),
            label="选择时间段（稳定/不稳定）"
        )
        ema_slider = gr.Slider(5, 60, value=20, step=1, label="EMA窗口（span）")

    run_btn = gr.Button("运行分析")

    out_image = gr.Image(label="结果图（Original / Wavelet / Trend / EMA）")
    out_text = gr.Textbox(label="指标输出", lines=12)

    download_png = gr.File(label="下载：对比图 PNG")
    download_csv = gr.File(label="下载：指标 CSV")

    run_btn.click(
        fn=run_gui,
        inputs=[wavelet_dropdown, segment_dropdown, ema_slider],
        outputs=[out_image, out_text, download_png, download_csv]
    )

# 如果你偶尔又遇到 502，把 inbrowser=False 或换端口即可
demo.launch()

