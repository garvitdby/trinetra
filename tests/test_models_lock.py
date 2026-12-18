import pytest

from scripts.fetch_models import RUNTIME, read_sums, sha256
from trinetra.config import load_config, models_dir


def test_runtime_models_have_checksums():
    sums = read_sums()
    cfg = load_config()
    assert all(cfg[k]["model"] in sums for k in RUNTIME)
    assert all(len(d) == 64 for d in sums.values())


@pytest.mark.parametrize("key", RUNTIME)
def test_local_model_matches_checksum(key):
    name = load_config()[key]["model"]
    path = models_dir() / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    assert sha256(path) == read_sums()[name]
