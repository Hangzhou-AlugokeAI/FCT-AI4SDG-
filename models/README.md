# Model artifact

The trained `building-segmentation.onnx` file is not included: no authorized training data or trained checkpoint was available when this repository starter was created. Do not replace it with an untrained or synthetic model and present the result as a trained detector.

Export the trained binary segmentation model to ONNX opset 12 or lower, using the input/output contract in the root README. Place it here or provide another path with `inference.py --model PATH`. Verify onnxruntime output shape and compare predictions with held-out, geographically separated annotations before operational use.
