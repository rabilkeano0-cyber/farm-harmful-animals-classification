"""Dataset, DataLoader, dan class weights berdasarkan manifest."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.preprocessing import eval_transform, train_transform

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "datasets" / "raw" / "chicken_disease" / "Train"
MANIFEST = ROOT / "datasets" / "splits" / "manifest.csv"


class PoultryDataset(Dataset):
    """Membaca gambar satu per satu dari disk, sehingga hemat RAM."""

    def __init__(self, split, transform):
        df = pd.read_csv(MANIFEST)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(IMAGE_DIR / row["image"]) as im:
            image = self.transform(im.convert("RGB"))
        return image, int(row["label_id"])


def make_loaders(batch_size=16, num_workers=2):
    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = PoultryDataset(split, train_transform() if is_train else eval_transform())
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=is_train, num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    return loaders


def class_weights(dataset):
    """Bobot berbanding terbalik dengan jumlah data, dihitung dari training set saja."""
    counts = dataset.df["label_id"].value_counts().sort_index()
    return torch.tensor((len(dataset) / (len(counts) * counts)).to_numpy(), dtype=torch.float32)


if __name__ == "__main__":
    # Uji cepat: jalankan dengan  pdm run python -m src.dataset
    loaders = make_loaders()
    images, labels = next(iter(loaders["train"]))
    print("CUDA tersedia:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Ukuran batch:", tuple(images.shape), "| label:", labels.tolist())
    print("Jumlah data:", {k: len(v.dataset) for k, v in loaders.items()})
    print("Class weights:", [round(w, 3) for w in class_weights(loaders["train"].dataset).tolist()])
