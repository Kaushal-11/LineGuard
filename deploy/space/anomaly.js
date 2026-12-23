// PatchCore (MVTec AD bottle) helpers for ONNX Runtime Web.
// The exported graph normalizes its outputs: score and map are in [0, 1], 0.5 is the threshold.

export const ANOMALY_SIZE = 256;
export const ANOMALY_THRESHOLD = 0.5;

// rgba: Uint8ClampedArray of a size x size image. ImageNet normalization is inside the graph.
export function toCHW(rgba, size = ANOMALY_SIZE) {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    out[i] = rgba[i * 4] / 255;
    out[plane + i] = rgba[i * 4 + 1] / 255;
    out[2 * plane + i] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

// Blue -> cyan -> yellow -> red, for v in [0, 1]
function heatColor(v) {
  const stops = [[0, 0, 255], [0, 255, 255], [255, 255, 0], [255, 0, 0]];
  const t = Math.min(Math.max(v, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * f));
}

// Overlay pixels: low scores stay transparent so the part remains visible.
export function heatmapRGBA(map, size = ANOMALY_SIZE, from = 0.3, maxAlpha = 0.6) {
  const out = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const [r, g, b] = heatColor(map[i]);
    const a = Math.min(Math.max((map[i] - from) / (ANOMALY_THRESHOLD - from), 0), 1);
    out.set([r, g, b, Math.round(a * maxAlpha * 255)], i * 4);
  }
  return out;
}

// Share of pixels above the threshold, i.e. the size of the predicted defect region.
export function maskArea(mask) {
  let n = 0;
  for (let i = 0; i < mask.length; i++) n += mask[i] ? 1 : 0;
  return n / mask.length;
}
