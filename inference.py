#!/usr/bin/env python3
"""Run a binary building-segmentation ONNX model on RGB images.

Expected model input: float32 [1, 3, 512, 512], RGB in [0, 1].
Expected model output: [1, 1, H, W] logits or probabilities.
Outputs are image-pixel masks/polygons only; no map georeferencing is inferred.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_SIZE = (512, 512)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input JPG/PNG file or directory")
    parser.add_argument("--model", default="models/building-segmentation.onnx", help="ONNX model path")
    parser.add_argument("--output-dir", default="outputs", help="Directory for masks, overlays and JSON")
    parser.add_argument("--threshold", type=float, default=0.5, help="Building probability threshold")
    parser.add_argument("--min-area", type=int, default=8, help="Discard components smaller than this many source pixels")
    parser.add_argument("--providers", nargs="+", default=["CPUExecutionProvider"])
    return parser.parse_args()


def preprocess(image_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    original_h, original_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, MODEL_SIZE, interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor), (original_h, original_w)


def output_to_probability(output: np.ndarray) -> np.ndarray:
    values = np.asarray(output, dtype=np.float32)
    values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"Expected a single-channel 2-D mask output, got shape {output.shape}")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        values = 1.0 / (1.0 + np.exp(-np.clip(values, -80.0, 80.0)))
    return np.clip(values, 0.0, 1.0)


def polygon_features(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, list[dict]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    features: list[dict] = []
    instance_id = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        component = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        instance_id += 1
        cleaned[component > 0] = 255
        rings = []
        for contour in contours:
            if cv2.contourArea(contour) < 1:
                continue
            points = contour[:, 0, :].astype(int).tolist()
            if len(points) < 3:
                continue
            points.append(points[0])
            rings.append(points)
        if not rings:
            continue
        features.append({
            "type": "Feature",
            "properties": {"instance_id": instance_id, "class": "building", "pixel_area": area},
            "geometry": {"type": "Polygon", "coordinates": rings},
        })
    return cleaned, features


def process_image(path: Path, session: ort.InferenceSession, output_dir: Path,
                  threshold: float, min_area: int) -> None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    tensor, (height, width) = preprocess(image)
    input_meta = session.get_inputs()[0]
    if input_meta.type != "tensor(float)":
        raise ValueError(f"Model input must be float32; found {input_meta.type}")
    result = session.run(None, {input_meta.name: tensor})
    if not result:
        raise ValueError("The ONNX model returned no outputs")
    probabilities = output_to_probability(result[0])
    probabilities = cv2.resize(probabilities, (width, height), interpolation=cv2.INTER_LINEAR)
    raw_mask = (probabilities >= threshold).astype(np.uint8)
    clean_mask, features = polygon_features(raw_mask, min_area)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    mask_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_overlay.png"
    json_path = output_dir / f"{stem}_instances.json"
    cv2.imwrite(str(mask_path), clean_mask)
    overlay = image.copy()
    tint = np.zeros_like(image)
    tint[:, :, 1] = 220
    selected = clean_mask > 0
    overlay[selected] = cv2.addWeighted(image, 0.45, tint, 0.55, 0)[selected]
    cv2.imwrite(str(overlay_path), overlay)
    document = {
        "type": "FeatureCollection",
        "properties": {
            "source_image": path.name,
            "coordinate_system": "image pixels; not georeferenced",
            "threshold": threshold,
            "min_area_pixels": min_area,
            "instance_method": "8-connected components; touching objects may merge",
        },
        "features": features,
    }
    json_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"{path.name}: {len(features)} candidate components -> {mask_path}, {overlay_path}, {json_path}")


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"ONNX model not found: {model_path}. Add trained weights (see models/README.md).")
    source = Path(args.input)
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        raise SystemExit(f"Input path does not exist: {source}")
    if not images:
        raise SystemExit(f"No JPG/PNG images found in {source}")
    available = ort.get_available_providers()
    providers = [p for p in args.providers if p in available]
    if not providers:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), providers=providers)
    for path in images:
        process_image(path, session, Path(args.output_dir), args.threshold, args.min_area)


if __name__ == "__main__":
    main()
