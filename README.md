# On-Device Object-Specific Photo Editor

An Edge AI-based image editing pipeline for prompt-guided object segmentation and localized image manipulation on resource-constrained mobile devices.

## Technologies
- MobileSAM
- PyTorch
- ONNX
- ONNX Runtime
- Python

## Current Progress
- MobileSAM image encoder exported to ONNX.
- Prompt encoder and mask decoder exported to ONNX.
- PyTorch and ONNX inference equivalence validated on a sample image.
- Full-resolution mask IoU of 1.0000 (rounded) across tested prompt configurations.

## Upcoming Work
- Real-image segmentation validation.
- On-device inference and performance benchmarking.
- MobileSAM and EdgeSAM comparison.
- Model quantization and optimization.
- Object-specific editing using OpenCV.
- Object removal using LaMa inpainting.

## External Dependency
MobileSAM: https://github.com/ChaoningZhang/MobileSAM

Validated repository commit: `f706ad9`

The MobileSAM repository and generated ONNX models are excluded from source control.