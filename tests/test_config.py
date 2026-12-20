from lineguard.config import load_config
from lineguard.paths import CONFIGS_DIR


def test_overrides_are_typed():
    cfg = load_config(CONFIGS_DIR / "detection" / "a0_yolov8s.yaml", ["seed=1", "cache=false"])
    assert cfg["seed"] == 1
    assert cfg["cache"] is False
    assert cfg["model"] == "yolov8s.pt"


def test_all_detection_configs_have_required_keys():
    for path in (CONFIGS_DIR / "detection").glob("*.yaml"):
        cfg = load_config(path)
        assert {"name", "model", "imgsz", "epochs", "seed"} <= cfg.keys(), path.name
        assert cfg["name"] == path.stem, f"{path.name}: name must match the file name"
