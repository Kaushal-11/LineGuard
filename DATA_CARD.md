# Data

| Dataset | Use | Size | Licence | Source |
|---|---|---|---|---|
| NEU-DET | Defect detection | 1,800 grayscale 200×200 images, 6 classes | Academic use; cite Song & Yan (2013), He et al. (2020) | Northeastern University (Kaggle mirror) |
| MVTec AD | Anomaly detection | 15 categories, ~5,350 images | CC BY-NC-SA 4.0 | mvtec.com |
| Manuals corpus | RAG | see `corpus/manifest.csv` | per document | public-domain / openly licensed docs |

## Splits

- NEU-DET has no official split. All images are pooled and split 70/15/15, stratified by
  class with seed 42. The lists are in `data/splits/`.
- MVTec AD uses its official split (train contains only good images).

## Limitations

- NEU-DET images have no physical scale, so defect sizes are relative to the image.
- Both datasets were captured under controlled lighting, unlike a real production line.
