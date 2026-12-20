"""Extract frozen DINOv2 features for the Tiny ImageNet Quick Start."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

ARCHIVE_ROOT = "tiny-imagenet-200"
FEATURE_DIM = 384


def training_images(archive):
    wnids = archive.read(f"{ARCHIVE_ROOT}/wnids.txt").decode().split()
    class_index = {wnid: index for index, wnid in enumerate(wnids)}
    names = sorted(
        name for name in archive.namelist()
        if name.startswith(f"{ARCHIVE_ROOT}/train/") and name.lower().endswith(".jpeg")
    )
    labels = np.asarray(
        [class_index[name.split("/")[2]] for name in names], dtype=np.int64
    )
    if len(class_index) != 200 or not np.array_equal(
        np.bincount(labels, minlength=200), np.full(200, 500)
    ):
        raise ValueError(
            "Expected 500 training images per class in the official Tiny ImageNet archive."
        )
    return names, labels


@torch.inference_mode()
def extract_features(model, archive, names, device, batch_size):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    features = np.empty((len(names), FEATURE_DIM), dtype=np.float32)
    for start in range(0, len(names), batch_size):
        images = []
        for name in names[start : start + batch_size]:
            with Image.open(BytesIO(archive.read(name))) as image:
                images.append(np.asarray(image.convert("RGB")))
        batch = torch.as_tensor(np.stack(images), device=device).permute(0, 3, 1, 2)
        batch = F.interpolate(
            batch.float() / 255,
            size=(224, 224),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        batch = (batch.clamp_(0, 1) - mean) / std
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            embedding = model(batch)
        features[start : start + len(images)] = F.normalize(
            embedding.float(), dim=1
        ).cpu().numpy()
    if not np.isfinite(features).all():
        raise ValueError("Feature extraction produced non-finite values.")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official tiny-imagenet-200.zip")
    parser.add_argument(
        "dinov2_repo", type=Path, help="Local checkout of facebookresearch/dinov2"
    )
    parser.add_argument("--output", type=Path, default=Path("fit-data.npz"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if not (args.dinov2_repo / "hubconf.py").is_file():
        parser.error("dinov2_repo must be a local DINOv2 checkout")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    with ZipFile(args.archive) as archive:
        names, labels = training_images(archive)
        train_ids, tuning_ids = train_test_split(
            np.arange(len(labels)), test_size=10000, stratify=labels, random_state=347
        )
        model = torch.hub.load(
            str(args.dinov2_repo.resolve()), "dinov2_vits14", source="local"
        ).eval().to(device)
        features = extract_features(model, archive, names, device, args.batch_size)

    np.savez(
        args.output,
        train=features[train_ids],
        train_y=labels[train_ids],
        val=features[tuning_ids],
        val_y=labels[tuning_ids],
    )
    print(
        f"Wrote {len(train_ids):,} fit and {len(tuning_ids):,} tuning rows "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
