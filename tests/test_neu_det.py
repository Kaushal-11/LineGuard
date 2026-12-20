from pathlib import Path

import pytest

from lineguard.data import neu_det
from lineguard.data.neu_det import Box, make_split, normalize_class, to_yolo_line

VOC_TEMPLATE = """<annotation>
  <filename>{stem}.jpg</filename>
  <size><width>200</width><height>200</height><depth>1</depth></size>
  <object><name>{cls}</name>
    <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>220</ymax></bndbox>
  </object>
</annotation>"""


def make_raw(tmp_path: Path, n_per_class: int = 20) -> Path:
    """Fake NEU-DET with the 'ANNOTATIONS/ + IMAGES/<class>/' layout and raw class names."""
    raw = tmp_path / "raw"
    for cls in ["crazing", "rolled-in_scale", "scratches"]:
        (raw / "IMAGES" / cls).mkdir(parents=True)
        (raw / "ANNOTATIONS").mkdir(parents=True, exist_ok=True)
        for i in range(1, n_per_class + 1):
            stem = f"{cls}_{i}"
            (raw / "IMAGES" / cls / f"{stem}.jpg").write_bytes(b"\xff\xd8fake")
            (raw / "ANNOTATIONS" / f"{stem}.xml").write_text(
                VOC_TEMPLATE.format(stem=stem, cls=cls), encoding="utf-8"
            )
    return raw


def test_normalize_class():
    assert normalize_class("rolled-in_scale") == "rolled_in_scale"
    assert normalize_class(" Pitted Surface ") == "pitted_surface"


def test_to_yolo_line_normalizes_and_clips():
    # ymax=220 is outside a 200 px image and must be clipped to 200
    line = to_yolo_line(Box("crazing", 10, 20, 110, 220), 200, 200)
    cls, cx, cy, w, h = line.split()
    assert cls == "0"
    assert float(cx) == pytest.approx(0.3)
    assert float(cy) == pytest.approx(0.55)
    assert float(w) == pytest.approx(0.5)
    assert float(h) == pytest.approx(0.9)


def test_make_split_is_stratified_deterministic_and_disjoint():
    by_class = {c: [f"{c}_{i}" for i in range(300)] for c in ["a", "b", "c"]}
    s1 = make_split(by_class, seed=42)
    s2 = make_split(by_class, seed=42)
    assert s1 == s2
    assert [len(s1[k]) for k in ("train", "val", "test")] == [630, 135, 135]
    assert not set(s1["train"]) & set(s1["test"])
    assert not set(s1["val"]) & set(s1["test"])
    for c in by_class:  # each class keeps the 70/15/15 ratio
        assert sum(x.startswith(c) for x in s1["test"]) == 45


def test_prepare_end_to_end_and_split_is_reused(tmp_path):
    raw = make_raw(tmp_path)
    splits = tmp_path / "splits"
    data_yaml = neu_det.prepare(raw, tmp_path / "out", splits_dir=splits)

    assert data_yaml.exists()
    assert (splits / "neu_det_test.txt").exists()
    n_labels = sum(1 for _ in (tmp_path / "out" / "labels").rglob("*.txt"))
    assert n_labels == 60
    label = next((tmp_path / "out" / "labels" / "train").glob("rolled-in_scale_*.txt"))
    assert label.read_text().startswith("4 ")  # rolled_in_scale is class 4

    # A second run with a different seed must reuse the committed split, not reshuffle.
    before = (splits / "neu_det_train.txt").read_text()
    neu_det.prepare(raw, tmp_path / "out2", splits_dir=splits, seed=999)
    assert (splits / "neu_det_train.txt").read_text() == before


def test_leakage_is_detected(tmp_path):
    raw = make_raw(tmp_path, n_per_class=5)
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "neu_det_train.txt").write_text("crazing_1\ncrazing_2\n")
    (splits / "neu_det_val.txt").write_text("crazing_2\n")
    (splits / "neu_det_test.txt").write_text("crazing_3\n")
    with pytest.raises(RuntimeError, match="leakage"):
        neu_det.prepare(raw, tmp_path / "out", splits_dir=splits)
