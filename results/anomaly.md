# Anomaly detection results (MVTec AD)

PatchCore trained only on defect-free images, one model per category, all 15 categories.

- Backbone: wide_resnet50_2 (ImageNet), features from layer2 + layer3
- Coreset: 10% of patch features kept in the memory bank
- Input: 256 x 256, no center crop
- Seed 42, one T4 GPU, anomalib 2.9.1
- Notebook: [02_anomaly_b0_patchcore](../notebooks/02_anomaly_b0_patchcore.ipynb)

## Per category

| Category | Image AUROC | Pixel AUROC | Pixel AUPRO | Train time | Test images |
|---|---|---|---|---|---|
| bottle | 1.000 | 0.986 | 0.945 | 87 s | 83 |
| cable | 0.990 | 0.985 | 0.930 | 106 s | 150 |
| capsule | 0.993 | 0.990 | 0.934 | 101 s | 132 |
| carpet | 0.987 | 0.991 | 0.949 | 164 s | 117 |
| grid | 0.991 | 0.982 | 0.914 | 131 s | 78 |
| hazelnut | 1.000 | 0.988 | 0.953 | 306 s | 110 |
| leather | 1.000 | 0.992 | 0.976 | 127 s | 124 |
| metal_nut | 0.998 | 0.987 | 0.942 | 95 s | 115 |
| pill | 0.947 | 0.981 | 0.951 | 146 s | 167 |
| screw | 0.967 | 0.989 | 0.939 | 201 s | 160 |
| tile | 1.000 | 0.956 | 0.864 | 108 s | 117 |
| toothbrush | 0.917 | 0.989 | 0.885 | 13 s | 42 |
| transistor | 0.993 | 0.973 | 0.947 | 96 s | 100 |
| wood | 0.987 | 0.931 | 0.886 | 126 s | 79 |
| zipper | 0.979 | 0.981 | 0.934 | 120 s | 151 |
| **Mean** | **0.983** | **0.980** | **0.930** | 128 s | |

Image AUROC: does the model rank defective parts above good ones. Pixel AUROC and AUPRO:
does the anomaly map land on the defect. AUPRO weights every defect region equally, so
small defects count as much as large ones. All three are threshold-free.

Train time is feature extraction plus coreset selection. All 15 categories took 32 min
to train and 6 min to test.

## Compared to the paper

| | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---|---|
| PatchCore-10% (Roth et al., CVPR 2022) | 0.990 | 0.981 | 0.935 |
| This run | 0.983 | 0.980 | 0.930 |

The pixel-level numbers match the paper. Image AUROC is 0.007 lower, almost all of it
from three categories: toothbrush (0.917), pill (0.947) and screw (0.967). The paper
uses a 224 px center crop, and this run uses the full 256 px image. Toothbrush also has
only 60 training and 42 test images, so a single misranked image moves its AUROC by
several points.

## Where it struggles

- **Small, low-contrast object defects (screw, pill).** These have the lowest image
  AUROC. In the screw example below the anomaly map peaks at the damaged tip, but
  the peak is weak, so the predicted mask is empty.
- **Thin defects (tile, wood).** Image AUROC is high, but AUPRO is the lowest
  (0.86–0.89). The anomaly map comes from patch features at 1/8 of the input
  resolution and is then smoothed. A crack a few pixels wide therefore shows up as a
  band several times wider (tile example below). The extra pixels count as false
  positives.

<img src="anomaly/b0_patchcore/examples/screw_manipulated_front.png" width="100%">
<img src="anomaly/b0_patchcore/examples/tile_crack.png" width="100%">

Each strip shows the input, the ground-truth mask, the anomaly map and the predicted
mask. One example per category is in
[anomaly/b0_patchcore/examples](anomaly/b0_patchcore/examples/).

## Notes

- `image_F1Score` in the raw files is not reported here. anomalib picks its decision
  threshold on the same images it is tested on (MVTec AD has no separate validation
  set), so F1 is optimistic. Choosing a threshold for a real line would need held-out
  defect images.

Raw files: [anomaly/b0_patchcore](anomaly/b0_patchcore/) (one JSON per category,
`summary.csv`)
