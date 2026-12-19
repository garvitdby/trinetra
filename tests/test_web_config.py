from scripts.gen_web_config import OUT, render


def test_web_config_in_sync():
    assert OUT.read_text(encoding="utf-8") == render(), "run: python -m scripts.gen_web_config"
