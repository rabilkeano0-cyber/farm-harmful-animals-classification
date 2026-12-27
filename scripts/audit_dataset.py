"""Tahap 1: audit dataset chicken_disease (tanpa mengubah gambar maupun label)."""
import hashlib
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "datasets" / "raw" / "chicken_disease.zip"
DATA_DIR = ROOT / "datasets" / "raw" / "chicken_disease"
OUT = ROOT / "results"
CLASSES = ["Healthy", "Coccidiosis", "Salmonella", "New Castle Disease"]
PREFIX = {"healthy": "Healthy", "cocci": "Coccidiosis", "salmo": "Salmonella", "ncd": "New Castle Disease"}
# Ambang korelasi piksel 32x32 (0,95 terbukti menghasilkan banyak positif palsu)
NEAR_DUP = 0.99
# Jumlah minimal titik cocok yang konsisten secara geometris
MIN_INLIERS = 12


def extract():
    if (DATA_DIR / "train_data.csv").exists():
        return
    if not ZIP_PATH.exists():
        sys.exit(f"ZIP tidak ditemukan: {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(DATA_DIR)


def normalize(x):
    x = x.astype(np.float32).reshape(len(x), -1)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def dihedral(t, k):
    """8 variasi: rotasi 0/90/180/270, masing-masing dengan dan tanpa cermin."""
    v = np.rot90(t, k % 4, axes=(1, 2))
    return v[:, :, ::-1] if k >= 4 else v


def same_scene_pairs(paths):
    """Foto adegan sama (beda sudut/crop/zoom): pencocokan titik SIFT + verifikasi RANSAC."""
    cv2.setRNGSeed(42)
    sift = cv2.SIFT_create(nfeatures=150)
    points, descs, owner = [], [], []
    for i, path in enumerate(paths):
        kp, d = sift.detectAndCompute(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE), None)
        d = np.zeros((0, 128), np.float32) if d is None else d[:150]
        points.append(np.float32([k.pt for k in kp[:len(d)]]))
        descs.append(d)
        owner += [i] * len(d)
    owner = np.array(owner)
    index = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
    index.add([np.vstack(descs)])
    index.train()
    exact, seen, found = cv2.BFMatcher(), set(), []
    for i in range(len(paths)):
        if len(descs[i]) < 8:
            continue
        votes = {}
        for matches in index.knnMatch(descs[i], k=6):
            for m in matches:
                j = int(owner[m.trainIdx])
                if j != i and m.distance < 220:
                    votes[j] = votes.get(j, 0) + 1
        for j, v in sorted(votes.items(), key=lambda x: -x[1])[:5]:
            key = (min(i, j), max(i, j))
            if v < 6 or key in seen or len(descs[j]) < 8:
                continue
            seen.add(key)
            good = [m[0] for m in exact.knnMatch(descs[i], descs[j], k=2)
                    if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < MIN_INLIERS:
                continue
            _, mask = cv2.estimateAffinePartial2D(
                points[i][[m.queryIdx for m in good]], points[j][[m.trainIdx for m in good]],
                ransacReprojThreshold=3)
            if mask is not None and int(mask.sum()) >= MIN_INLIERS:
                found.append((i, j, int(mask.sum())))
    return found


def main():
    extract()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "train_data.csv")
    files = {p.name: p for p in (DATA_DIR / "Train").iterdir() if p.is_file()}

    rows, thumbs = [], []
    for name, label in zip(df["images"], df["label"]):
        r = {"image": name, "label": label, "exists": name in files, "readable": False,
             "width": 0, "height": 0, "mode": "", "md5": "", "pixel_md5": ""}
        thumb = np.zeros((32, 32), np.uint8)
        if r["exists"]:
            try:
                r["md5"] = hashlib.md5(files[name].read_bytes()).hexdigest()
                with Image.open(files[name]) as im:
                    r["mode"] = im.mode
                    rgb = im.convert("RGB")  # memaksa seluruh piksel didekode
                r["width"], r["height"] = rgb.size
                r["pixel_md5"] = hashlib.md5(rgb.tobytes()).hexdigest()
                thumb = np.asarray(rgb.convert("L").resize((32, 32), Image.LANCZOS))
                r["readable"] = True
            except Exception as e:
                print(f"Gagal membaca {name}: {e}")
        stem = name.split(".")[0].lower()
        r["filename_prefix"] = stem
        r["pcr"] = stem.startswith("pcr")  # awalan "pcr" tetap merujuk kelas yang sama
        r["prefix_matches_label"] = PREFIX.get(stem.removeprefix("pcr")) == label
        rows.append(r)
        thumbs.append(thumb)

    rep = pd.DataFrame(rows)
    thumbs = np.stack(thumbs)

    # Union-find: gambar yang berkaitan mendapat group_id yang sama
    parent = list(range(len(rep)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    valid = np.flatnonzero(rep["readable"].to_numpy())
    base = normalize(thumbs[valid])
    best = np.full((len(valid), len(valid)), -1.0, dtype=np.float32)
    for k in range(8):
        best = np.maximum(best, base @ normalize(dihedral(thumbs[valid], k)).T)
    best = np.maximum(best, best.T)
    np.fill_diagonal(best, -1)

    pairs = []
    for a, b in zip(*np.where(np.triu(best >= NEAR_DUP, 1))):
        i, j = int(valid[a]), int(valid[b])
        parent[find(i)] = find(j)
        pairs.append({"image_a": rep.image[i], "label_a": rep.label[i], "image_b": rep.image[j],
                      "label_b": rep.label[j], "similarity": round(float(best[a, b]), 4)})
    scene = []
    paths = [files[rep.image[i]] for i in valid]
    for a, b, n in same_scene_pairs(paths):
        i, j = int(valid[a]), int(valid[b])
        if best[a, b] >= NEAR_DUP:
            continue
        parent[find(i)] = find(j)
        scene.append({"image_a": rep.image[i], "label_a": rep.label[i], "image_b": rep.image[j],
                      "label_b": rep.label[j], "inliers": n})
    pd.DataFrame(scene, columns=["image_a", "label_a", "image_b", "label_b", "inliers"]) \
        .sort_values("inliers", ascending=False).to_csv(OUT / "same_scene_pairs.csv", index=False)

    for col in ("md5", "pixel_md5"):
        for _, g in rep[rep[col] != ""].groupby(col):
            for i in g.index[1:]:
                parent[find(i)] = find(g.index[0])

    rep["group_id"] = [find(i) for i in range(len(rep))]
    rep["group_size"] = rep.groupby("group_id")["image"].transform("size")
    rep["max_similarity"] = np.nan
    rep.loc[valid, "max_similarity"] = best.max(1).round(4)
    rep.to_csv(OUT / "audit_report.csv", index=False)
    pd.DataFrame(pairs, columns=["image_a", "label_a", "image_b", "label_b", "similarity"]) \
        .sort_values("similarity", ascending=False).to_csv(OUT / "duplicate_pairs.csv", index=False)

    counts = df["label"].value_counts().reindex(CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASSES, counts.values, color="#2e7d32")
    ax.bar_label(bars, labels=[f"{n} ({n / len(df):.1%})" for n in counts.values])
    ax.set(title=f"Distribusi Kelas (n={len(df)})", ylabel="Jumlah gambar")
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png", dpi=150)

    fig, axes = plt.subplots(4, 5, figsize=(11, 9.5))
    for row, cls in zip(axes, CLASSES):
        sample = rep[(rep.label == cls) & rep.readable].sample(5, random_state=42)
        for ax, name in zip(row, sample.image):
            with Image.open(files[name]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"{cls}\n{name}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "sample_images.png", dpi=130)

    dup_groups = rep[rep.group_size > 1].groupby("group_id")
    print("=== RINGKASAN AUDIT ===")
    print("Baris CSV:", len(df), "| File gambar:", len(files))
    print("Nama ganda di CSV:", int(df.images.duplicated().sum()))
    print("Di CSV tapi tidak ada:", int((~rep.exists).sum()), "| File tanpa label:", len(set(files) - set(df.images)))
    print("Gambar rusak:", int((rep.exists & ~rep.readable).sum()))
    print(counts.to_string())
    print("Label di luar 4 kelas:", sorted(set(df.label) - set(CLASSES)))
    print("Dimensi:", rep.groupby(["width", "height", "mode"]).size().to_dict())
    print("Awalan nama:", rep.filename_prefix.value_counts().to_dict())
    print("Awalan tidak cocok label:", int((~rep.prefix_matches_label).sum()))
    print("Kelompok bertentangan:")
    for _, g in dup_groups:
        if g.label.nunique() > 1:
            print("  ", ", ".join(f"{n} [{l}]" for n, l in zip(g.image, g.label)))
    for col in ("md5", "pixel_md5"):
        d = rep[rep.duplicated(col, keep=False) & (rep[col] != "")]
        print(f"Duplikat {col}: {len(d)} file dalam {d[col].nunique()} kelompok")
    print("Pasangan hampir identik:", len(pairs))
    print("Pasangan adegan sama (SIFT):", len(scene),
          "| beda label:", sum(x["label_a"] != x["label_b"] for x in scene))
    print("Kelompok terkait:", dup_groups.ngroups, "| File terlibat:", int((rep.group_size > 1).sum()))
    print("Kelompok dengan label bertentangan:", int((dup_groups.label.nunique() > 1).sum()))
    print("Ukuran kelompok terbesar:", int(rep.group_size.max()))


if __name__ == "__main__":
    main()
