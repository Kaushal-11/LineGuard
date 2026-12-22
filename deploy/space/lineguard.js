// YOLO pre/postprocessing for ONNX Runtime Web. Mirrors src/lineguard/detection/onnx_detector.py.

export const NAMES = [
  "crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches",
];

// Bilinear resize of RGBA pixels, same arithmetic as cv2.resize INTER_LINEAR on uint8.
function resizeBilinear(src, sw, sh, dw, dh) {
  const coef = (dstLen, srcLen) => {
    const scale = srcLen / dstLen;
    const idx = new Int32Array(dstLen);
    const w0 = new Int32Array(dstLen);
    for (let d = 0; d < dstLen; d++) {
      let f = (d + 0.5) * scale - 0.5;
      let s = Math.floor(f);
      f -= s;
      if (s < 0) { f = 0; s = 0; }
      if (s >= srcLen - 1) { f = 0; s = srcLen - 1; }
      idx[d] = s;
      w0[d] = Math.round((1 - f) * 2048);
    }
    return [idx, w0];
  };
  const [xi, xw] = coef(dw, sw);
  const [yi, yw] = coef(dh, sh);
  const out = new Uint8ClampedArray(dw * dh * 3);
  for (let y = 0; y < dh; y++) {
    const y0 = yi[y], y1 = Math.min(y0 + 1, sh - 1), b0 = yw[y], b1 = 2048 - b0;
    for (let x = 0; x < dw; x++) {
      const x0 = xi[x], x1 = Math.min(x0 + 1, sw - 1), a0 = xw[x], a1 = 2048 - a0;
      for (let c = 0; c < 3; c++) {
        const r0 = src[(y0 * sw + x0) * 4 + c] * a0 + src[(y0 * sw + x1) * 4 + c] * a1;
        const r1 = src[(y1 * sw + x0) * 4 + c] * a0 + src[(y1 * sw + x1) * 4 + c] * a1;
        // cv2's SIMD rounding
        out[(y * dw + x) * 3 + c] = (((r0 >> 4) * b0 >> 16) + ((r1 >> 4) * b1 >> 16) + 2) >> 2;
      }
    }
  }
  return out;
}

// rgba: Uint8ClampedArray (w*h*4). Returns the NCHW float32 tensor data and the letterbox.
export function preprocess(rgba, w, h, size) {
  const scale = Math.min(size / h, size / w);
  const nw = Math.round(w * scale), nh = Math.round(h * scale);
  const px = Math.floor((size - nw) / 2), py = Math.floor((size - nh) / 2);
  const resized = resizeBilinear(rgba, w, h, nw, nh);
  const data = new Float32Array(3 * size * size).fill(114 / 255);
  const plane = size * size;
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = (y * nw + x) * 3, o = (y + py) * size + (x + px);
      data[o] = resized[i] / 255;
      data[plane + o] = resized[i + 1] / 255;
      data[2 * plane + o] = resized[i + 2] / 255;
    }
  }
  return { data, scale, pad: [px, py] };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return inter / (area(a) + area(b) - inter + 1e-9);
}

// pred: Float32Array of shape [4 + classes, anchors]
export function postprocess(pred, anchors, scale, pad, w, h, conf = 0.25, iouThres = 0.5) {
  const nc = pred.length / anchors - 4;
  const cand = [];
  for (let j = 0; j < anchors; j++) {
    let best = 0, cls = 0;
    for (let c = 0; c < nc; c++) {
      const s = pred[(4 + c) * anchors + j];
      if (s > best) { best = s; cls = c; }
    }
    if (best <= conf) continue;
    const cx = pred[j], cy = pred[anchors + j], bw = pred[2 * anchors + j], bh = pred[3 * anchors + j];
    const clip = (v, hi) => Math.min(Math.max(v, 0), hi);
    const box = [
      clip((cx - bw / 2 - pad[0]) / scale, w), clip((cy - bh / 2 - pad[1]) / scale, h),
      clip((cx + bw / 2 - pad[0]) / scale, w), clip((cy + bh / 2 - pad[1]) / scale, h),
    ];
    cand.push({ cls, confidence: best, xyxy: box });
  }
  cand.sort((a, b) => b.confidence - a.confidence);
  const keep = [];
  for (const c of cand) {
    if (keep.every((k) => k.cls !== c.cls || iou(k.xyxy, c.xyxy) <= iouThres)) keep.push(c);
  }
  return keep.slice(0, 300).map((k) => ({ ...k, cls: NAMES[k.cls] }));
}

// Same text as lineguard.rag.report.detection_to_query
export function detectionToQuery(d, w, h) {
  const [x1, y1, x2, y2] = [d.xyxy[0] / w, d.xyxy[1] / h, d.xyxy[2] / w, d.xyxy[3] / h];
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const vert = cy < 1 / 3 ? "upper" : cy > 2 / 3 ? "lower" : "middle";
  const horiz = cx < 1 / 3 ? "left" : cx > 2 / 3 ? "right" : "center";
  const pos = vert === "middle" && horiz === "center" ? "center" : `${vert}-${horiz}`;
  const area = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const name = d.cls.replaceAll("_", " ");
  return (
    `${name} defect on steel surface, ${pos}, ` +
    `covering about ${Math.round(area * 100)}% of the inspected area. ` +
    `Probable causes of ${name} and recommended maintenance and corrective actions.`
  );
}
