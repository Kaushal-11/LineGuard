# LineGuard

Visual defect inspection for manufacturing, plus a RAG assistant for maintenance
documentation.

- **Defect detection:** YOLO trained on NEU-DET steel surface defects (6 classes)
- **Anomaly detection:** PatchCore on MVTec AD, trained only on defect-free images
- **Maintenance assistant:** hybrid retrieval (BM25 + bge-m3 + reranker) over technical
  manuals. It turns a detection into a report that cites its sources.
- **Serving:** FastAPI + Docker, with a Gradio demo

## Results so far

| Component | Data | Result |
|---|---|---|
| Detection, YOLOv8s | NEU-DET test split | mAP@0.5 **0.769**, mAP@0.5:0.95 0.428 |
| Detection, YOLO11s | NEU-DET test split | mAP@0.5 0.754, mAP@0.5:0.95 **0.433** |
| Detection, YOLO11s, mosaic off | NEU-DET test split | mAP@0.5 0.741, keeps **82%** of it under blur/noise/JPEG/lighting (vs 72-74% with mosaic) |
| CPU inference (ONNX, 2 vCPU) | 640 px | ~130-150 ms per image |

Details: [results/detection.md](results/detection.md)

## Training (GPU notebooks)

Training runs in Kaggle notebooks on a free T4 GPU. There is one notebook per stage:

| Notebook | |
|---|---|
| 01_detection_<run> ([a0](notebooks/01_detection_a0_yolov8s.ipynb), [a1](notebooks/01_detection_a1_yolo11s.ipynb), [a3](notebooks/01_detection_a3_no_mosaic.ipynb)) | NEU-DET split, YOLO training, evaluation, robustness test, ONNX export and latency (one executed notebook per run) |
| [01_detection_eval](notebooks/01_detection_eval.ipynb) | Re-evaluate a trained run without retraining |
| [02_anomaly](notebooks/02_anomaly.ipynb) | PatchCore on all 15 MVTec AD categories |
| [03_rag](notebooks/03_rag.ipynb) | Corpus indexing and RAG evaluation |

Each notebook clones this repo, installs it, and calls the package's commands. Datasets
are attached as notebook inputs. Weights and results are written to the notebook output.

## Local setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,api]"
pytest
```

Prepare NEU-DET (works on CPU):

```bash
pip install -e ".[detection]"
python scripts/download_neu_det.py
python -m lineguard.data.neu_det
```

## Commands

```bash
# detection
python -m lineguard.detection.train --config configs/detection/a0_yolov8s.yaml --resume
python -m lineguard.detection.evaluate --weights runs/detection/a0_yolov8s/weights/best.pt
python -m lineguard.detection.robustness --weights runs/detection/a0_yolov8s/weights/best.pt
python -m lineguard.detection.export --weights runs/detection/a0_yolov8s/weights/best.pt
python scripts/benchmark_latency.py --onnx runs/detection/a0_yolov8s/weights/best.onnx --batch 1 8

# anomaly detection
python -m lineguard.anomaly.train --config configs/anomaly/patchcore.yaml
python -m lineguard.anomaly.evaluate --name b0_patchcore

# demo and API
pip install -e ".[demo]"
LINEGUARD_DET_WEIGHTS=path/to/best.pt python app/demo.py
uvicorn lineguard.api.main:app --reload
```

## Project structure

```
configs/        experiment configs (detection, anomaly, rag)
src/lineguard/
  data/         NEU-DET -> YOLO conversion and fixed split
  detection/    train, evaluate, robustness, export
  anomaly/      PatchCore training and evaluation
  rag/          ingestion, retrieval, report generation, evaluation
  api/          FastAPI service
app/            Gradio demo
notebooks/      GPU notebooks
scripts/        dataset download, latency benchmark
tests/
```

## Data

See [DATA_CARD.md](DATA_CARD.md). Datasets and model weights are not included in the repo.
