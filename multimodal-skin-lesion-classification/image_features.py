"""Experiment 2. Extract 27 numbers per photograph, one image at a time."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.util import img_as_ubyte


def extract_image_features(image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((256, 256))
        image_array = np.array(image)

    # Colour: 6 RGB + 6 HSV features
    hsv = rgb2hsv(image_array)
    features = {"img_id": image_path.name}

    for i, colour in enumerate(["red", "green", "blue"]):
        features[f"{colour}_mean"] = image_array[:, :, i].mean()
        features[f"{colour}_std"] = image_array[:, :, i].std()

    for i, colour in enumerate(["hue", "saturation", "value"]):
        features[f"{colour}_mean"] = hsv[:, :, i].mean()
        features[f"{colour}_std"] = hsv[:, :, i].std()

    # Texture: 5 GLCM features
    gray = img_as_ubyte(rgb2gray(image_array))
    glcm = graycomatrix(
        gray,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True
    )

    for prop in ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]:
        features[f"glcm_{prop}"] = graycoprops(glcm, prop).mean()

    # Texture: 10 LBP frequencies
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(11))
    lbp_hist = lbp_hist / lbp_hist.sum()

    for i in range(10):
        features[f"lbp_{i}"] = lbp_hist[i]

    return features


def get_image_features(img_ids, image_folder, output):
    image_folder = Path(image_folder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if img_ids.isna().any() or not img_ids.is_unique:
        raise ValueError("Each metadata row needs a unique img_id.")

    # The photos can be in several extracted folders. Match by filename.
    wanted = set(img_ids)
    paths = {}
    for path in image_folder.rglob("*.png"):
        if path.name not in wanted or not path.is_file():
            continue
        if path.name in paths:
            raise ValueError(f"Two copies of {path.name}: {paths[path.name]} and {path}")
        paths[path.name] = path

    missing = sorted(wanted.difference(paths))
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} of {len(wanted)} PNGs under {image_folder.resolve()}. "
            f"First missing image: {missing[0]}. Unzip the images or change image_folder."
        )

    # Reuse completed work while the files and extraction code stay the same.
    cache = output / "image_features.csv"
    source_file = output / "image_sources.csv"
    sources = pd.DataFrame({
        "img_id": img_ids.to_list(),
        "bytes": [paths[name].stat().st_size for name in img_ids],
        "modified_ns": [paths[name].stat().st_mtime_ns for name in img_ids]
    })

    reuse = (cache.exists() and source_file.exists()
             and cache.stat().st_mtime_ns >= Path(__file__).stat().st_mtime_ns
             and sources.equals(pd.read_csv(source_file)))

    if reuse:
        print("Loading saved image features...", flush=True)
        image_features = pd.read_csv(cache, float_precision="round_trip")
    else:
        rows = []
        for i, img_id in enumerate(img_ids, start=1):
            try:
                rows.append(extract_image_features(paths[img_id]))
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot process {paths[img_id]}") from error
            if i == 1 or i % 100 == 0 or i == len(img_ids):
                print(f"Processed {i}/{len(img_ids)} images", flush=True)
        image_features = pd.DataFrame(rows)

    if (image_features.shape != (len(img_ids), 28)
            or image_features["img_id"].to_list() != img_ids.to_list()
            or not np.isfinite(image_features.drop(columns="img_id").to_numpy()).all()):
        raise ValueError(f"Invalid image features. Check the images and remove {cache} before retrying.")

    if not reuse:
        image_features.to_csv(cache, index=False)
        sources.to_csv(source_file, index=False)
    return image_features

