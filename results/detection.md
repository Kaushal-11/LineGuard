# Detection results (NEU-DET)

All runs: 100 epochs, batch 16, seed 42, one T4 GPU.
Split: 1260 train / 271 val / 269 test images (`data/splits/`). One seed per run so far.

| Run | Model | Change vs. previous | Notebook |
|---|---|---|---|
| a0_yolov8s | YOLOv8s | baseline (640 px, mosaic on) | [01_detection_a0_yolov8s](../notebooks/01_detection_a0_yolov8s.ipynb) |
| a1_yolo11s | YOLO11s | newer architecture | [01_detection_a1_yolo11s](../notebooks/01_detection_a1_yolo11s.ipynb) |
| a3_no_mosaic | YOLO11s | mosaic augmentation off | [01_detection_a3_no_mosaic](../notebooks/01_detection_a3_no_mosaic.ipynb) |

## Overall

| Run | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Test P | Test R |
|---|---|---|---|---|---|---|
| a0_yolov8s | **0.738** | 0.409 | **0.769** | 0.428 | 0.728 | 0.743 |
| a1_yolo11s | 0.722 | **0.417** | 0.754 | **0.433** | **0.734** | 0.680 |
| a3_no_mosaic | 0.721 | 0.412 | 0.741 | 0.418 | 0.671 | **0.766** |

On clean images the three runs are within about 0.03 of each other, and no run wins every
metric. With ~270 images per split that is within run-to-run noise. Extra seeds are
needed before calling a winner on clean accuracy.

## Per class (test AP@0.5)

| Class | a0_yolov8s | a1_yolo11s | a3_no_mosaic |
|---|---|---|---|
| scratches | 0.935 | 0.948 | 0.923 |
| patches | 0.863 | 0.887 | 0.892 |
| inclusion | 0.829 | 0.835 | 0.846 |
| pitted_surface | 0.817 | 0.777 | 0.790 |
| rolled_in_scale | 0.669 | 0.644 | 0.547 |
| crazing | 0.503 | 0.433 | 0.450 |

Crazing and rolled-in scale are the weakest classes in every run. Both are low-contrast
textures that cover large parts of the image, and their box boundaries are not well
defined in the labels.

<img src="detection/a1_yolo11s/test_plots/BoxPR_curve.svg" width="49%"> <img src="detection/a3_no_mosaic/test_plots/BoxPR_curve.svg" width="49%">

## Robustness (test set, mAP@0.5)

| Corruption | Severity | a0_yolov8s | a1_yolo11s | a3_no_mosaic |
|---|---|---|---|---|
| none | | 0.769 | 0.754 | 0.741 |
| Brightness +15/30/45% | 1 / 2 / 3 | 0.755 / 0.737 / 0.723 | 0.753 / 0.748 / 0.739 | 0.747 / 0.728 / 0.724 |
| Brightness -15/30/45% | 1 / 2 / 3 | 0.769 / 0.755 / 0.720 | 0.763 / 0.746 / 0.714 | 0.743 / 0.738 / 0.724 |
| Motion blur 3/5/7 px | 1 / 2 / 3 | 0.609 / 0.496 / 0.398 | 0.649 / 0.515 / 0.438 | **0.702 / 0.621 / 0.539** |
| Gaussian noise σ 8/16/24 | 1 / 2 / 3 | 0.552 / 0.322 / 0.218 | 0.554 / 0.286 / 0.176 | **0.633 / 0.390 / 0.225** |
| JPEG quality 50/25/10 | 1 / 2 / 3 | 0.653 / 0.482 / 0.141 | 0.659 / 0.519 / 0.095 | **0.715 / 0.612 / 0.288** |
| **Mean over all 15** | | 0.555 | 0.557 | **0.609** |
| **Retained vs. clean** | | 72% | 74% | **82%** |

Lighting changes cost at most 6% in every run. Sensor noise, motion blur and heavy
compression are the real risks.

Turning mosaic off costs a little clean accuracy on test, but the model holds up much
better under degradation. At 7 px of motion blur it keeps 0.539 mAP against 0.438 for
the same model trained with mosaic, and at JPEG quality 10 it keeps 0.288 against 0.095.
A likely reason is that mosaic shrinks and tiles images, so the model sees fewer
full-resolution surface textures in training. That is a hypothesis and still needs seeds
to confirm. On a line this matters more than the clean-test difference, because blur
from line speed and camera noise are exactly what changes between stations.

## Speed

| Setup | a0_yolov8s | a1_yolo11s | a3_no_mosaic |
|---|---|---|---|
| T4 GPU, PyTorch, inference per image | 12.1 ms | 11.4 ms | 11.7 ms |
| ONNX Runtime CPU (2 vCPU), batch 1, p50 / p95 | 153 / 169 ms | 134 / 151 ms | 129 / 141 ms |
| ONNX Runtime CPU (2 vCPU), batch 8 | 6.2 img/s | 6.7 img/s | 7.4 img/s |
| Weights size | 22.5 MB | 19.2 MB | 19.2 MB |

a1 and a3 have the same architecture, so their speed differences are measurement noise
on the shared Kaggle CPU.

Raw files: [a0_yolov8s](detection/a0_yolov8s/), [a1_yolo11s](detection/a1_yolo11s/),
[a3_no_mosaic](detection/a3_no_mosaic/)
