"""Transformasi gambar untuk training dan evaluasi (dipakai kedua model)."""
from torchvision import transforms

IMAGE_SIZE = 224
# Statistik ImageNet, sesuai bobot pretrained MobileNetV2 dan ResNet50
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform():
    """Augmentasi ringan; hue dan saturasi tidak diubah karena warna kotoran informatif."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    """Untuk validation, testing, dan inferensi aplikasi: tanpa augmentasi."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
