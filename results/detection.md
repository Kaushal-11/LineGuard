# Detection results (NEU-DET)

All runs: 640 px, 100 epochs, batch 16, mosaic on, seed 42, one T4 GPU.
Split: 1260 train / 271 val / 269 test images (`data/splits/`). One seed per run so far.

| Run | Model | Notebook |
|---|---|---|
| a0_yolov8s | YOLOv8s | [01_detection_a0_yolov8s](../notebooks/01_detection_a0_yolov8s.ipynb) |
| a1_yolo11s | YOLO11s | [01_detection_a1_yolo11s](../notebooks/01_detection_a1_yolo11s.ipynb) |

## Overall

| Run | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Test P | Test R |
|---|---|---|---|---|---|---|
| a0_yolov8s | **0.738** | 0.409 | **0.769** | 0.428 | 0.728 | **0.743** |
| a1_yolo11s | 0.722 | **0.417** | 0.754 | **0.433** | **0.734** | 0.680 |

The two models are within about 0.015 of each other on every metric, and neither wins on
both. With ~270 images per split, that gap is smaller than the run-to-run noise, so
they are effectively tied on accuracy. YOLO11s is smaller (19 MB vs 22 MB) and faster on
CPU (134 ms vs 153 ms), so it is the base model for the next experiments.

## Per class (test AP@0.5)

| Class | a0_yolov8s | a1_yolo11s |
|---|---|---|
| scratches | 0.935 | 0.948 |
| patches | 0.863 | 0.887 |
| inclusion | 0.829 | 0.835 |
| pitted_surface | 0.817 | 0.777 |
| rolled_in_scale | 0.669 | 0.644 |
| crazing | 0.503 | 0.433 |

Crazing and rolled-in scale are the weakest classes for both models. Both are
low-contrast textures that cover large parts of the image, and their box boundaries are
not well defined in the labels.

<img src="detection/a0_yolov8s/test_plots/BoxPR_curve.svg" width="49%"> <img src="detection/a1_yolo11s/test_plots/BoxPR_curve.svg" width="49%">

## Robustness (test set, mAP@0.5)

| Corruption | Severity | a0_yolov8s | a1_yolo11s |
|---|---|---|---|
| none | | 0.769 | 0.754 |
| Brightness +15/30/45% | 1 / 2 / 3 | 0.755 / 0.737 / 0.723 | 0.753 / 0.748 / 0.739 |
| Brightness -15/30/45% | 1 / 2 / 3 | 0.769 / 0.755 / 0.720 | 0.763 / 0.746 / 0.714 |
| Motion blur 3/5/7 px | 1 / 2 / 3 | 0.609 / 0.496 / 0.398 | 0.649 / 0.515 / 0.438 |
| Gaussian noise σ 8/16/24 | 1 / 2 / 3 | 0.552 / 0.322 / 0.218 | 0.554 / 0.286 / 0.176 |
| JPEG quality 50/25/10 | 1 / 2 / 3 | 0.653 / 0.482 / 0.141 | 0.659 / 0.519 / 0.095 |

Lighting changes cost at most 6% for either model. Sensor noise, motion blur and heavy
compression are the real risks: at the strongest noise level mAP drops by 72-77%. YOLO11s
handles motion blur a little better, and YOLOv8s handles strong noise a little better.
On a line this points to exposure time / line speed and camera noise as the things to
control, and to noise and blur augmentation during training.

## Speed

| Setup | a0_yolov8s | a1_yolo11s |
|---|---|---|
| T4 GPU, PyTorch, inference per image | 12.1 ms | 11.4 ms |
| ONNX Runtime CPU (2 vCPU), batch 1, p50 / p95 | 153 / 169 ms | 134 / 151 ms |
| ONNX Runtime CPU (2 vCPU), batch 8 | 6.2 img/s | 6.7 img/s |
| Weights size | 22.5 MB | 19.2 MB |

Raw files: [a0_yolov8s](detection/a0_yolov8s/), [a1_yolo11s](detection/a1_yolo11s/)
