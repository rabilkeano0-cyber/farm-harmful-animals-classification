"""Prediksi satu gambar (CPU atau GPU)."""
import time
import torch
from src.preprocessing import eval_transform
from src.models import CLASSES


def predict(model, image):
    device = next(model.parameters()).device

    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)

    # Sinkronisasi GPU sebelum pengukuran
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()

    with torch.inference_mode():
        prob = model(x).softmax(1)[0]

    # Pastikan operasi GPU selesai sebelum waktu dihitung
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    ms = (time.perf_counter() - start) * 1000

    prob = prob.cpu().tolist()
    return dict(zip(CLASSES, prob)), ms
