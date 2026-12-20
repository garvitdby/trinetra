"""Download the runtime ONNX models from the Hugging Face Hub and verify their SHA-256.

  python scripts/fetch_models.py --repo <hf-user>/trinetra-models [--rev <commit sha>]

Fetches the weapon, fire_smoke and accident models named in config/config.yaml; checksums
come from config/models.sha256 (written by scripts/publish_models.py). Stdlib + PyYAML only,
so the Dockerfile can run it.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUMS = ROOT / "config" / "models.sha256"
RUNTIME = ("weapon", "fire_smoke", "accident")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(path: Path = SUMS) -> dict[str, str]:
    """`<sha256> [*]<file>` lines, as written by sha256sum."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            out[name.lstrip("*")] = digest
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--repo", required=True, help="<hf-user>/<repo-name>")
    ap.add_argument("--rev", default="main", help="branch or commit sha (pin a sha)")
    ap.add_argument("--dest", default=str(ROOT / "models" / "onnx"))
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    sums = read_sums()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for key in RUNTIME:
        name = cfg[key]["model"]
        if name not in sums:
            sys.exit(f"{name} has no checksum in {SUMS.name}")
        target = dest / name
        if target.exists() and sha256(target) == sums[name]:
            print(f"ok      {name}")
            continue
        url = f"https://huggingface.co/{args.repo}/resolve/{args.rev}/{name}"
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != sums[name]:
            tmp.unlink()
            sys.exit(f"Checksum mismatch for {name} from {url}")
        tmp.replace(target)
        print(f"fetched {name}")


if __name__ == "__main__":
    main()
