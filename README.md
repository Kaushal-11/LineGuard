# LineGuard

Visual defect inspection for manufacturing, plus a RAG assistant for maintenance
documentation.

- **Defect detection:** YOLO trained on NEU-DET steel surface defects (6 classes)
- **Anomaly detection:** PatchCore on MVTec AD, trained only on defect-free images
- **Maintenance assistant:** hybrid retrieval (BM25 + bge-m3 + reranker) over technical
  manuals. It turns a detection into a report that cites its sources.
- **Serving:** FastAPI + Docker, with a Gradio demo

## Training on Google Colab

Training runs on a free Colab T4. There is one notebook per stage:

| Notebook | |
|---|---|
| [01_detection_colab](notebooks/01_detection_colab.ipynb) | NEU-DET download and split, YOLO training, evaluation, robustness test, ONNX export |
| [02_anomaly_colab](notebooks/02_anomaly_colab.ipynb) | PatchCore on all 15 MVTec AD categories |
| [03_rag_colab](notebooks/03_rag_colab.ipynb) | Corpus indexing and RAG evaluation |

The notebooks clone this repo and call the package's commands. Checkpoints and results
are saved to Google Drive (`MyDrive/lineguard/`), so training can resume after a
disconnect.

Setup:
1. Runtime -> Change runtime type -> T4 GPU
2. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab Secrets (needed for the NEU-DET download)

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
notebooks/      Colab notebooks
scripts/        dataset download, latency benchmark
tests/
```

## Data

See [DATA_CARD.md](DATA_CARD.md). Datasets and model weights are not included in the repo.
