# Detection results (NEU-DET)

Run `a0_yolov8s`: YOLOv8s, 640 px, 100 epochs, batch 16, mosaic on, seed 42, one T4 GPU.
Split: 1260 train / 271 val / 269 test images (`data/splits/`). Single seed so far.

## Overall

| Split | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|
| val | 0.738 | 0.409 | 0.732 | 0.694 |
| **test** | **0.769** | **0.428** | 0.728 | 0.743 |

The val and test sets only have ~270 images each, so a difference of 0.03 between them is
within the noise. Extra seeds will give a better estimate.

## Per class (test)

| Class | AP@0.5 | AP@0.5:0.95 |
|---|---|---|
| scratches | 0.935 | 0.588 |
| patches | 0.863 | 0.530 |
| inclusion | 0.829 | 0.461 |
| pitted_surface | 0.817 | 0.514 |
| rolled_in_scale | 0.669 | 0.308 |
| crazing | 0.503 | 0.165 |

Crazing and rolled-in scale are the weakest classes. Both are low-contrast textures that
cover large parts of the image, and their box boundaries are not well defined in the
labels.

![PR curve](detection/a0_yolov8s/test_plots/BoxPR_curve.svg)
![Confusion matrix](detection/a0_yolov8s/test_plots/confusion_matrix_normalized.svg)

## Robustness (test set, mAP@0.5)

Clean: 0.769

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|---|---|---|---|
| Brightness +15/30/45% | 0.755 | 0.737 | 0.723 |
| Brightness -15/30/45% | 0.769 | 0.755 | 0.720 |
| Motion blur (3/5/7 px) | 0.609 | 0.496 | 0.398 |
| Gaussian noise (σ 8/16/24) | 0.552 | 0.322 | 0.218 |
| JPEG (quality 50/25/10) | 0.653 | 0.482 | 0.141 |

Lighting changes cost at most 6%. Sensor noise, motion blur and compression are the real
risks: mAP falls 72% at the strongest noise level and 48% at 7 px of motion blur. On a
line this points to exposure time / line speed and camera noise as the things to control,
and to noise and blur augmentation during training.

## Speed

| Setup | Latency |
|---|---|
| T4 GPU, PyTorch (Ultralytics val) | ~12 ms inference per image |
| ONNX Runtime, Kaggle CPU (2 vCPU), batch 1 | p50 153 ms, p95 169 ms (6.5 img/s) |
| ONNX Runtime, Kaggle CPU (2 vCPU), batch 8 | p50 1285 ms per batch (6.2 img/s) |

Raw files: [detection/a0_yolov8s/](detection/a0_yolov8s/)
