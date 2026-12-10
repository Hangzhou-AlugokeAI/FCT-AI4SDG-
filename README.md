# Abuja Building Footprints — inference starter
https://drive.google.com/drive/folders/1Do1A2N6V5Hdh6IPTY0lLbfMnVpxUBWuj?usp=sharing
This repository is being organized for a responsible, evidence-led building-footprint workflow for the Federal Capital Territory (FCT), Nigeria. The supplied dataset description identifies 16,026 RGB tiles (512 × 512 px, approximately 0.5 m resolution) and COCO instance annotations, but the dataset files and trained weights were not present in the repository when this starter was prepared.

## Current status — important

This commit provides a runnable inference interface and environment definition, **not a trained model or validated Abuja findings**. `models/building-segmentation.onnx` must be supplied by training/exporting on authorized data before inference can run. A synthetic image generator is provided only for checking image loading and CLI behavior; it is not satellite imagery and must not be used for accuracy claims. Since model weights and sample imagery were not available as repository files, neither is represented as a real trained/sample artifact here.

## Package layout

```text
.
├── inference.py
├── requirements.txt
├── Dockerfile
├── models/
│   └── README.md
├── dataset/
│   ├── README.md
│   └── make_demo_sample.py
└── outputs/                 # created by inference; not committed
```

## Model contract

The inference script expects `models/building-segmentation.onnx` (or `--model PATH`) with:

- ONNX opset **12 or lower** for OSE compatibility.
- One float32 input shaped `[1, 3, 512, 512]`, RGB, scaled to `[0, 1]`.
- One output shaped `[1, 1, H, W]` containing building logits or probabilities. Logits are sigmoid-converted; probabilities are thresholded directly.

Postprocessing thresholds the raster and extracts connected components as candidate building instances. Touching buildings can merge; this simple baseline does not replace a trained instance-segmentation model. Review the model's output contract before using a third-party export.

## Run

Python 3.11 is used in the Docker image. Install dependencies with `pip install -r requirements.txt`, then:

```bash
python dataset/make_demo_sample.py
# After adding a compatible trained ONNX model:
python inference.py --input dataset/demo_sample.png --output-dir outputs
```

The inference output includes a binary mask PNG, an overlay PNG and pixel-coordinate polygon GeoJSON-like JSON (image pixel coordinates, **not georeferenced coordinates**). Use `--threshold` and `--min-area` to tune postprocessing on held-out validation data. No accuracy metric is calculated by this script.

## Data, validation, and responsible use

Obtain the authorized imagery and COCO `annotations.json` before training. Split validation by geography/scene rather than randomly by adjacent tiles to reduce spatial leakage. Validate segmentation quality and field-check candidate outputs before planning use. Do not treat model outputs as proof of informality, service access, tenure, or individual identity; do not use them to target clearance or enforcement. Community consent, policy approval, privacy review, and field verification are prerequisites for any operational camera/imaging layer.
