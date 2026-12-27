"""Tahap 2: membuat manifest split train/val/test yang bebas kebocoran data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "audit_report.csv"
IMAGE_DIR = ROOT / "datasets" / "raw" / "chicken_disease" / "Train"
MANIFEST = ROOT / "datasets" / "splits" / "manifest.csv"
SUMMARY = ROOT / "results" / "split_summary.csv"
CLASSES = ["Healthy", "Coccidiosis", "Salmonella", "New Castle Disease"]
SEED = 42


def main():
    if not AUDIT.exists():
        raise SystemExit("Jalankan scripts/audit_dataset.py terlebih dahulu.")
    df = pd.read_csv(AUDIT)
    total = len(df)
    if not df["readable"].all():
        raise SystemExit("Ada gambar yang tidak terbaca. Periksa audit_report.csv.")

    # 1) Buang gambar identik yang labelnya bertentangan
    conflict = df.groupby("pixel_md5")["label"].transform("nunique") > 1
    df = df[~conflict]
    # 2) Sisakan satu wakil dari setiap duplikat persis
    n_before = len(df)
    df = df.sort_values("image").drop_duplicates("pixel_md5").reset_index(drop=True)
    print(f"Awal: {total} | label bertentangan dibuang: {int(conflict.sum())} | "
          f"duplikat dibuang: {n_before - len(df)} | dipakai: {len(df)}")

    # 3) Split 70/15/15: 20 lipatan berstrata dan berkelompok (14 + 3 + 3)
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    df["split"] = "train"
    for fold, (_, idx) in enumerate(splitter.split(df, df["label"], df["group_id"])):
        if fold < 3:
            df.loc[idx, "split"] = "val"
        elif fold < 6:
            df.loc[idx, "split"] = "test"
    df["label_id"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})

    # Validasi: tidak boleh ada kebocoran
    assert df.groupby("group_id")["split"].nunique().max() == 1, "Kelompok bocor antar split"
    assert df["pixel_md5"].is_unique, "Masih ada duplikat"
    assert df["label_id"].notna().all(), "Ada label tidak dikenal"
    assert all((IMAGE_DIR / n).is_file() for n in df["image"]), "Ada gambar hilang"

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df[["image", "label", "label_id", "group_id", "split"]].to_csv(MANIFEST, index=False)
    table = pd.crosstab(df["label"], df["split"]).reindex(index=CLASSES, columns=["train", "val", "test"])
    table.loc["TOTAL"] = table.sum()
    table.to_csv(SUMMARY)
    print(table.to_string())
    print("Validasi kebocoran: LULUS")


if __name__ == "__main__":
    main()
