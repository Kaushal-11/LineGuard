# Detection results (NEU-DET)

All runs: 100 epochs, batch 16, seed 42, one T4 GPU.
Split: 1260 train / 271 val / 269 test images (`data/splits/`). a0, a1 and a3 have one
seed each. a2 was repeated with seeds 1 and 2 ([below](#seeds-a2_imgsz320)).
Model choices are made on the val split. Test numbers are reported but not used to pick.

| Run | Model | Change | Notebook |
|---|---|---|---|
| a0_yolov8s | YOLOv8s | baseline (640 px, mosaic on) | [01_detection_a0_yolov8s](../notebooks/01_detection_a0_yolov8s.ipynb) |
| a1_yolo11s | YOLO11s | newer architecture | [01_detection_a1_yolo11s](../notebooks/01_detection_a1_yolo11s.ipynb) |
| a2_imgsz320 | YOLO11s | 320 px input (native images are 200 px) | [01_detection_a2_imgsz320](../notebooks/01_detection_a2_imgsz320.ipynb) |
| a3_no_mosaic | YOLO11s | mosaic augmentation off | [01_detection_a3_no_mosaic](../notebooks/01_detection_a3_no_mosaic.ipynb) |
| a2_imgsz320_s1, _s2 | YOLO11s | a2 with seeds 1 and 2 | [01_detection_a2_imgsz320_seeds](../notebooks/01_detection_a2_imgsz320_seeds.ipynb) |

## Overall

| Run | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Test P | Test R |
|---|---|---|---|---|---|---|
| a0_yolov8s | **0.738** | 0.409 | **0.769** | 0.428 | 0.728 | 0.743 |
| a1_yolo11s | 0.722 | **0.417** | 0.754 | **0.433** | **0.734** | 0.680 |
| a2_imgsz320 | 0.724 | 0.407 | 0.722 | 0.414 | 0.674 | 0.701 |
| a3_no_mosaic | 0.721 | 0.412 | 0.741 | 0.418 | 0.671 | **0.766** |

On val, all four runs are within 0.017 mAP@0.5 of each other. With ~270 images per
split that is within run-to-run noise, so clean accuracy does not separate them. The
differences show up in robustness and speed.

## Per class (test AP@0.5)

| Class | a0_yolov8s | a1_yolo11s | a2_imgsz320 | a3_no_mosaic |
|---|---|---|---|---|
| scratches | 0.935 | 0.948 | 0.909 | 0.923 |
| patches | 0.863 | 0.887 | 0.865 | 0.892 |
| inclusion | 0.829 | 0.835 | 0.841 | 0.846 |
| pitted_surface | 0.817 | 0.777 | 0.769 | 0.790 |
| rolled_in_scale | 0.669 | 0.644 | 0.576 | 0.547 |
| crazing | 0.503 | 0.433 | 0.372 | 0.450 |

Crazing and rolled-in scale are the weakest classes in every run. Both are low-contrast
textures that cover large parts of the image, and their box boundaries are not well
defined in the labels.

<img src="detection/a2_imgsz320/test_plots/BoxPR_curve.svg" width="49%"> <img src="detection/a3_no_mosaic/test_plots/BoxPR_curve.svg" width="49%">

## Robustness (test set, mAP@0.5)

| Corruption | Severity | a0_yolov8s | a1_yolo11s | a2_imgsz320 | a3_no_mosaic |
|---|---|---|---|---|---|
| none | | 0.769 | 0.754 | 0.722 | 0.741 |
| Brightness +15/30/45% | 1 / 2 / 3 | 0.755 / 0.737 / 0.723 | 0.753 / 0.748 / 0.739 | 0.725 / 0.705 / 0.702 | 0.747 / 0.728 / 0.724 |
| Brightness -15/30/45% | 1 / 2 / 3 | 0.769 / 0.755 / 0.720 | 0.763 / 0.746 / 0.714 | 0.726 / 0.706 / 0.673 | 0.743 / 0.738 / 0.724 |
| Motion blur 3/5/7 px | 1 / 2 / 3 | 0.609 / 0.496 / 0.398 | 0.649 / 0.515 / 0.438 | 0.660 / 0.570 / 0.511 | **0.702 / 0.621 / 0.539** |
| Gaussian noise σ 8/16/24 | 1 / 2 / 3 | 0.552 / 0.322 / 0.218 | 0.554 / 0.286 / 0.176 | 0.584 / 0.358 / **0.234** | **0.633 / 0.390** / 0.225 |
| JPEG quality 50/25/10 | 1 / 2 / 3 | 0.653 / 0.482 / 0.141 | 0.659 / 0.519 / 0.095 | **0.717 / 0.650 / 0.324** | 0.715 / 0.612 / 0.288 |
| **Mean over all 15** | | 0.555 | 0.557 | 0.590 | **0.609** |
| **Retained vs. clean** | | 72% | 74% | **82%** | **82%** |

Corruptions are applied to the native 200 px images, before the model resizes them.

Lighting changes cost at most 7% in every run. Sensor noise, motion blur and heavy
compression are the real risks.

Two separate changes make YOLO11s noticeably more robust. Turning mosaic off (a3) and
dropping the input size to 320 px (a2) each raise the share of accuracy kept under
corruption from 74% to 82%. At JPEG quality 10, for example, a1 keeps 0.095 mAP, while
a2 and a3 keep 0.324 and 0.288. Both changes plausibly make the model rely less on
fine, pixel-level texture: a 320 px input does not upsample the 200 px image as much,
and without mosaic the model is not trained on shrunken tiles. This is a hypothesis.
The seed runs below confirm the a2 result, but not yet why it happens.

## Seeds (a2_imgsz320)

The same config trained with three seeds. Seed 42 is the original a2 run.

| Seed | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Mean corrupted mAP@0.5 | Retained |
|---|---|---|---|---|---|---|
| 42 | 0.724 | 0.407 | 0.722 | 0.414 | 0.590 | 82% |
| 1 | 0.724 | 0.399 | 0.738 | 0.422 | 0.589 | 80% |
| 2 | 0.711 | 0.406 | 0.724 | 0.415 | 0.565 | 78% |
| **Mean ± std** | **0.720 ± 0.007** | **0.404 ± 0.004** | **0.728 ± 0.008** | **0.417 ± 0.004** | **0.581 ± 0.014** | **80% ± 2%** |

Std is the sample std over the three seeds.

| Corruption (mean of 3 severities) | a1_yolo11s (seed 42) | a2_imgsz320 (3 seeds) |
|---|---|---|
| Brightness up | 0.747 | 0.720 ± 0.009 |
| Brightness down | 0.741 | 0.710 ± 0.010 |
| Motion blur | 0.534 | 0.557 ± 0.023 |
| Gaussian noise | 0.339 | 0.372 ± 0.022 |
| JPEG | 0.424 | 0.547 ± 0.028 |

Per class (test AP@0.5, mean ± std): scratches 0.914 ± 0.005, patches 0.867 ± 0.004,
inclusion 0.845 ± 0.007, pitted surface 0.759 ± 0.035, rolled-in scale 0.600 ± 0.023,
crazing 0.383 ± 0.014.

What the seeds show:

- Val mAP@0.5 varies by 0.013 between seeds of the same config. That is about the
  spread between all four configs (0.017), so clean val accuracy really does not
  separate them.
- The robustness gain holds. Across seeds a2 keeps 78–82% of its accuracy under
  corruption, while a1 keeps 74% and a0 72%. Most of the gain comes from JPEG
  compression (0.547 vs. 0.424), followed by noise and blur.
- On test, a2 is 0.728 ± 0.008, a little below the 640 px runs (0.741–0.769). Those runs
  have a single seed each, so the size of the gap is uncertain. It is likely a real cost
  of the smaller input of around 0.02–0.03 mAP@0.5.
- a3 (82%, one seed) is in the same range as a2. Telling them apart would need seeds for
  a3 too.

## Speed

| Setup | a0_yolov8s | a1_yolo11s | a2_imgsz320 | a3_no_mosaic |
|---|---|---|---|---|
| T4 GPU, PyTorch, inference per image | 12.1 ms | 11.4 ms | **3.4 ms** | 11.7 ms |
| ONNX Runtime CPU (2 vCPU), batch 1, p50 / p95 | 153 / 169 ms | 134 / 151 ms | **34 / 36 ms** | 129 / 141 ms |
| ONNX Runtime CPU (2 vCPU), batch 8 | 6.2 img/s | 6.7 img/s | **30.0 img/s** | 7.4 img/s |
| Weights size | 22.5 MB | 19.2 MB | 19.1 MB | 19.2 MB |

At 320 px the model is about 4x faster on both CPU and GPU, because it processes a
quarter of the pixels. On a 2-core CPU that is the difference between ~7 and ~30
parts inspected per second.

## Current choice

**a2_imgsz320.** It ties the other runs on val mAP (0.720 ± 0.007 over 3 seeds) and keeps
80% ± 2% of its accuracy under corruption, against 72–74% for the 640 px mosaic runs. It
is also 4x faster than any 640 px run. The cost is about 0.02–0.03 test mAP@0.5 against
the 640 px runs. For a line that needs ~30 parts/s on a CPU and sees compression and
sensor noise, that is the better trade.

Raw files: [a0_yolov8s](detection/a0_yolov8s/), [a1_yolo11s](detection/a1_yolo11s/),
[a2_imgsz320](detection/a2_imgsz320/) ([s1](detection/a2_imgsz320_s1/),
[s2](detection/a2_imgsz320_s2/)), [a3_no_mosaic](detection/a3_no_mosaic/)
