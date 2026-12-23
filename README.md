# LineGuard

Visual defect inspection for manufacturing, plus a RAG assistant for maintenance
documentation.

- **Defect detection:** YOLO trained on NEU-DET steel surface defects (6 classes)
- **Anomaly detection:** PatchCore on MVTec AD, trained only on defect-free images
- **Maintenance assistant:** hybrid retrieval on Qdrant (BM25 + bge-m3, then a reranker)
  over maintenance documents, with Qwen2.5-7B answering and writing reports that cite their
  sources.
- **Serving:** FastAPI + Docker. The detector also runs in the browser:
  **[live demo](https://huggingface.co/spaces/Kaushalb11/lineguard)**

## Results

Four detection runs on NEU-DET, compared on accuracy, robustness and speed. The chosen
config (320 px) is averaged over 3 seeds; the others have one seed each.

| Run | Test mAP@0.5 | Accuracy kept under blur/noise/JPEG/lighting | CPU latency (ONNX, 2 vCPU) |
|---|---|---|---|
| YOLOv8s, 640 px | **0.769** | 72% | 153 ms |
| YOLO11s, 640 px | 0.754 | 74% | 134 ms |
| YOLO11s, 320 px (3 seeds) | 0.728 ± 0.008 | **80% ± 2%** | **34 ms** |
| YOLO11s, 640 px, mosaic off | 0.741 | **82%** | 129 ms |

Details: [results/detection.md](results/detection.md)

PatchCore on all 15 MVTec AD categories, trained only on defect-free images:

| | Image AUROC | Pixel AUROC | Pixel AUPRO |
|---|---|---|---|
| PatchCore (WideResNet-50, 10% coreset), mean of 15 | 0.983 | 0.980 | 0.930 |

Details: [results/anomaly.md](results/anomaly.md)

Maintenance assistant on 101 questions over 26 documents (805 chunks), 600-token chunks:

| Retrieval | hit@5 | MRR@10 |
|---|---|---|
| BM25 (Qdrant sparse) | 0.967 | 0.790 |
| Dense (bge-m3) | 0.890 | 0.747 |
| Hybrid (Qdrant RRF) | 0.967 | 0.819 |
| Hybrid + reranker | **0.978** | **0.875** |

Qwen2.5-7B with the top 5 passages: 81% of answers correct as judged by the model itself
(89% after a manual check of the ones it marked wrong). It refused all 10 unanswerable
questions and 3 of the 91 answerable ones.

The questions reuse the documents' wording. On 30 of them rewritten in a line engineer's own
words, BM25 drops from 0.933 to 0.400 hit@5 while hybrid + reranker keeps 0.867, but the
model refuses 43% of them (run 2 in the details).

Details: [results/rag.md](results/rag.md)

## Training (GPU notebooks)

Training runs in Kaggle notebooks on a free T4 GPU. There is one notebook per stage:

| Notebook | |
|---|---|
| 01_detection_<run> ([a0](notebooks/01_detection_a0_yolov8s.ipynb), [a1](notebooks/01_detection_a1_yolo11s.ipynb), [a2](notebooks/01_detection_a2_imgsz320.ipynb), [a3](notebooks/01_detection_a3_no_mosaic.ipynb), [a2 seeds](notebooks/01_detection_a2_imgsz320_seeds.ipynb)) | NEU-DET split, YOLO training, evaluation, robustness test, ONNX export and latency (one executed notebook per run) |
| [02_anomaly_b0_patchcore](notebooks/02_anomaly_b0_patchcore.ipynb) | PatchCore on all 15 MVTec AD categories |
| [03_rag_qwen7b](notebooks/03_rag_qwen7b.ipynb) | Corpus download, Qdrant indexing, retrieval ablation, answer and report generation |
| [03_rag_v2_citations_rephrased](notebooks/03_rag_v2_citations_rephrased.ipynb) | Numbered citations, strict refusals, rephrased question set |
| [03_rag_v3_query_rewrite](notebooks/03_rag_v3_query_rewrite.ipynb) | Query rewriting and a looser refusal rule (tried, not kept) |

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

```

## API and demo

Both run the detector with ONNX Runtime on CPU (no torch). The model is downloaded from
[Hugging Face](https://huggingface.co/Kaushalb11/lineguard-neu-det-yolo) on first use, or
set `LINEGUARD_DET_ONNX` to a local `.onnx` file.

```bash
pip install -e ".[api]"
uvicorn lineguard.api.main:app --reload
curl -F image=@app/examples/scratches_114.jpg localhost:8000/inspect
```

```json
{
  "image_size": [200, 200],
  "detections": [
    {"cls": "scratches", "confidence": 0.8138, "xyxy": [151.1, 0.7, 177.0, 200.0],
     "query": "scratches defect on steel surface, middle-right, covering about 13% ..."},
    ...
  ],
  "timings_ms": {"preprocess": 2.63, "inference": 49.16, "postprocess": 0.85}
}
```

Each detection carries a retrieval query for the maintenance assistant. Docker:

```bash
docker build -f docker/Dockerfile -t lineguard .
docker run -p 8000:8000 lineguard
```

With the Qdrant vector database for the maintenance assistant (both images are free and run
locally):

```bash
docker compose -f docker/docker-compose.yml up -d
python -m lineguard.rag.index --qdrant http://localhost:6333
```

The [live demo](https://huggingface.co/spaces/Kaushalb11/lineguard) runs the same model in
the browser with ONNX Runtime Web (`deploy/space/`, deployed with `scripts/deploy_space.py`).
The Gradio version runs locally:

```bash
pip install -e ".[demo]"
python app/demo.py
```

## Project structure

```
configs/        experiment configs (detection, anomaly, rag)
src/lineguard/
  data/         NEU-DET -> YOLO conversion and fixed split
  detection/    train, evaluate, robustness, export
  anomaly/      PatchCore training and evaluation
  rag/          ingestion, Qdrant hybrid retrieval, report generation, evaluation
  api/          FastAPI service
app/            Gradio demo and example images
deploy/space/   browser demo (static Hugging Face Space)
notebooks/      GPU notebooks
scripts/        dataset and corpus download, latency benchmark, Space deploy
tests/
```

## Data

See [DATA_CARD.md](DATA_CARD.md). Datasets are not included in the repo, apart from six
NEU-DET test images in `app/examples/`. Trained weights are on
[Hugging Face](https://huggingface.co/Kaushalb11/lineguard-neu-det-yolo).
