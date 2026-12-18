from pathlib import Path

import cv2
import pytest

from trinetra.config import load_config, models_dir

FIXTURES = Path(__file__).parent / "fixtures"


def model_present(section: str, key: str = "model") -> bool:
    return (models_dir() / load_config()[section][key]).exists()


needs_models = pytest.mark.skipif(
    not all(model_present(s) for s in ("weapon", "fire_smoke", "accident")),
    reason="ONNX models missing: run scripts/fetch_models.py",
)


@pytest.fixture(scope="session")
def gun_img():
    return cv2.imread(str(FIXTURES / "weapon_gun.jpg"))


@pytest.fixture(scope="session")
def accident_img():
    return cv2.imread(str(FIXTURES / "accident.jpg"))
