"""Evaluasi MobileNetV2 dan ResNet50 pada test set yang sama.

Waktu inferensi diukur dengan warm-up dan CUDA synchronization.
Nilai inference_ms adalah median waktu forward pass batch=1 (GPU/CPU),
tidak termasuk pembacaan file dan preprocessing PIL.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from src.dataset import make_loaders
from src.models import CLASSES, NAMES, ROOT, load_model


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_forward(model, device, warmup=20, repeats=100):
    """Benchmark forward pass batch=1 dengan sinkronisasi perangkat."""
    model.eval()
    sample = torch.zeros(1, 3, 224, 224, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        sync(device)

        durations = []
        for _ in range(repeats):
            sync(device)
            start = __import__("time").perf_counter()
            model(sample)
            sync(device)
            durations.append((__import__("time").perf_counter() - start) * 1000)

    return float(np.median(durations)), float(np.percentile(durations, 95))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device evaluasi:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    loader = make_loaders(batch_size=16, num_workers=0)["test"]
    dataset = loader.dataset
    df = dataset.df.reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("Test set kosong. Periksa datasets/splits/manifest.csv.")

    y_true = []
    for _, labels in loader:
        y_true.extend(labels.tolist())
    y_true = np.asarray(y_true)

    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    reports = []

    pcr_mask = df["image"].str.lower().str.startswith("pcr").to_numpy()
    if len(pcr_mask) != len(y_true):
        raise RuntimeError("Urutan/ukuran manifest test tidak cocok dengan label test.")

    for key, display_name in NAMES.items():
        ckpt = ROOT / "models" / f"{key}_best.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")

        model = load_model(key, device).eval()
        y_pred = []
        with torch.inference_mode():
            for images, _ in loader:
                logits = model(images.to(device, non_blocking=True))
                y_pred.extend(logits.argmax(1).cpu().tolist())

        y_pred = np.asarray(y_pred)
        if len(y_pred) != len(y_true):
            raise RuntimeError(f"Jumlah prediksi {display_name} tidak sama dengan test set.")

        report = classification_report(
            y_true, y_pred, labels=range(len(CLASSES)),
            target_names=CLASSES, output_dict=True, zero_division=0
        )
        reports.append(
            f"=== {display_name} ===\n" +
            classification_report(
                y_true, y_pred, labels=range(len(CLASSES)),
                target_names=CLASSES, digits=4, zero_division=0
            ) + "\n"
        )

        macro = report["macro avg"]
        weighted = report["weighted avg"]
        latency_p50, latency_p95 = benchmark_forward(model, device)

        row = {
            "model": display_name,
            "accuracy": float((y_true == y_pred).mean()),
            "macro_precision": macro["precision"],
            "macro_recall": macro["recall"],
            "macro_f1": macro["f1-score"],
            "weighted_precision": weighted["precision"],
            "weighted_recall": weighted["recall"],
            "weighted_f1": weighted["f1-score"],
            "inference_ms": latency_p50,
            "inference_ms_p95": latency_p95,
            "inference_measurement": "forward-only, batch=1, synchronized",
            "device": str(device),
            "test_samples": int(len(y_true)),
        }
        for cls in CLASSES:
            row[f"recall_{cls}"] = report[cls]["recall"]

        if pcr_mask.any():
            row["accuracy_pcr"] = float((y_true[pcr_mask] == y_pred[pcr_mask]).mean())
        else:
            row["accuracy_pcr"] = np.nan
        if (~pcr_mask).any():
            row["accuracy_farm"] = float((y_true[~pcr_mask] == y_pred[~pcr_mask]).mean())
        else:
            row["accuracy_farm"] = np.nan

        rows.append(row)

        disp = ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=range(len(CLASSES)),
            display_labels=CLASSES, cmap="Greens", xticks_rotation=30
        )
        disp.ax_.set_title(display_name)
        disp.figure_.tight_layout()
        disp.figure_.savefig(out / f"confusion_matrix_{key}.png", dpi=130)
        plt.close(disp.figure_)

    result = pd.DataFrame(rows)
    result.to_csv(out / "comparison_results.csv", index=False)
    (out / "classification_report.txt").write_text(
        "\n".join(reports), encoding="utf-8"
    )

    ax = result.set_index("model")[
        ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    ].T.plot.bar(figsize=(9, 4), ylim=(0, 1), rot=15)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "model_comparison.png", dpi=130)
    plt.close(ax.figure)

    print("\n=== HASIL EVALUASI TEST SET ===")
    print(result.to_string(index=False))
    print("\nTest samples:", len(y_true))
    print("Simpan hasil ke:", out)


if __name__ == "__main__":
    main()
