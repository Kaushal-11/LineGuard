import numpy as np
import pytest

pytest.importorskip("cv2")

from lineguard.detection.onnx_detector import letterbox, nms, postprocess  # noqa: E402


def test_letterbox_pads_to_square():
    img = np.zeros((100, 200, 3), np.uint8)
    out, scale, (px, py) = letterbox(img, 320)
    assert out.shape == (320, 320, 3)
    assert scale == pytest.approx(1.6)
    assert (px, py) == (0, 80)
    assert out[0, 0, 0] == 114


def test_nms_drops_overlapping_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    scores = np.array([0.9, 0.8, 0.7])
    assert nms(boxes, scores, 0.5) == [0, 2]


def make_pred(rows, n_cls=2):
    # rows: (cx, cy, w, h, cls, score) in letterboxed pixels
    pred = np.zeros((4 + n_cls, len(rows)), np.float32)
    for j, (cx, cy, w, h, c, s) in enumerate(rows):
        pred[:4, j] = cx, cy, w, h
        pred[4 + c, j] = s
    return pred


def test_postprocess_maps_back_to_original_pixels():
    # 100x200 image letterboxed to 320: scale 1.6, pad_y 80
    pred = make_pred([(160, 160, 32, 32, 1, 0.9), (50, 50, 10, 10, 0, 0.1)])
    boxes = postprocess(pred, ["a", "b"], 1.6, (0, 80), (100, 200), conf=0.25)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.cls == "b"
    assert b.xyxy == pytest.approx((90, 40, 110, 60))


def test_postprocess_nms_is_per_class():
    pred = make_pred([(50, 50, 20, 20, 0, 0.9), (50, 50, 20, 20, 1, 0.8)])
    boxes = postprocess(pred, ["a", "b"], 1.0, (0, 0), (100, 100))
    assert sorted(b.cls for b in boxes) == ["a", "b"]


def test_postprocess_empty():
    pred = make_pred([(50, 50, 20, 20, 0, 0.1)])
    assert postprocess(pred, ["a", "b"], 1.0, (0, 0), (100, 100)) == []
