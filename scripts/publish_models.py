"""Upload the ONNX models to a Hugging Face Hub model repo (needs requirements-dev.txt).

  Log in first with `huggingface-cli login` (or set HF_TOKEN); never commit the token.
  python -m scripts.publish_models --repo <user>/trinetra-models            # private repo
  python -m scripts.publish_models --repo <user>/trinetra-models --public   # Docker needs public

Rewrites config/models.sha256 (commit it) and prints the commit sha to pin as MODELS_REV.
"""

import argparse
import sys

from scripts.fetch_models import ROOT, SUMS, sha256

MODELS = ROOT / "models" / "onnx"
FILES = [
    "weapon_yolo11n_fp16.onnx",
    "weapon_yolo11n.onnx",
    "fire_smoke_yolo11n_fp16.onnx",
    "fire_smoke_yolo11n.onnx",
    "accident_cnn.onnx",
    "yolo11n_coco_fp16.onnx",
    "yolo11n_coco.onnx",
]

CARD = """---
license: other
license_name: mixed-see-card
library_name: onnx
tags: [object-detection, yolo11, onnx, cctv, fire-detection, weapon-detection]
---
# TriNetra ONNX models

Runtime models for TriNetra, privacy-first CCTV analytics. Decision support only; read the
limitations before use.

| File | What | Input | Output | Licence |
|---|---|---|---|---|
| `weapon_yolo11n_fp16.onnx` | YOLO11n: gun, heavy-weapon, knife (knife unreliable) | float32 [1,3,640,640] RGB 0..1, letterboxed | [1,7,8400] | AGPL-3.0 |
| `fire_smoke_yolo11n_fp16.onnx` | YOLO11n: smoke, fire | same | [1,6,8400] | AGPL-3.0 |
| `*_yolo11n.onnx` | FP32 versions of the above | same | same | AGPL-3.0 |
| `yolo11n_coco_fp16.onnx` | COCO-pretrained YOLO11n (Ultralytics) for Guarded Object, unchanged weights | same | [1,84,8400] | AGPL-3.0 |
| `yolo11n_coco.onnx` | FP32 version of the above | same | same | AGPL-3.0 |
| `accident_cnn.onnx` | Experimental still-image accident classifier (small Keras CNN) | float32 [1,250,250,3] RGB 0..255 | [1,2] | Unknown |

FP16 files keep float32 inputs and outputs. Measured metrics and failure modes are in
`docs/metrics.md` in the project repository.

## Licences and credits
- YOLO11 by Ultralytics (AGPL-3.0); the fine-tuned and COCO YOLO11n weights are AGPL-3.0 too.
- `accident_cnn.onnx` was trained from a public Kaggle notebook on a Kaggle still-image set;
  its licence has not been confirmed, so don't reuse it outside TriNetra.
- Weapon data: Roboflow Universe weapon-detection-m7qso v16 (CC BY 4.0).
- Fire/smoke data: D-Fire, Venâncio et al. 2022 (CC0 1.0; some source images keep their
  providers' terms).

## SHA-256
{sums}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--repo", required=True, help="<hf-user>/<repo-name>")
    ap.add_argument("--public", action="store_true", help="make the repo public (default private)")
    args = ap.parse_args()
    missing = [f for f in FILES if not (MODELS / f).exists()]
    if missing:
        sys.exit(f"Missing in {MODELS}: {', '.join(missing)}")

    from huggingface_hub import CommitOperationAdd, HfApi, get_token

    if not get_token():
        sys.exit("Not logged in: run `huggingface-cli login` or set HF_TOKEN.")
    digests = {f: sha256(MODELS / f) for f in FILES}
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    ops = [CommitOperationAdd(f, str(MODELS / f)) for f in FILES]
    card = CARD.format(sums="\n".join(f"- `{f}`: `{d}`" for f, d in digests.items()))
    ops.append(CommitOperationAdd("README.md", card.encode()))
    info = api.create_commit(args.repo, ops, commit_message="Upload TriNetra ONNX models")

    header = "# SHA-256 of the published models (scripts/publish_models.py rewrites this; fetch_models.py checks it)\n"
    SUMS.write_bytes((header + "".join(f"{d}  {f}\n" for f, d in digests.items())).encode())
    print(f"Uploaded to https://huggingface.co/{args.repo}  commit {info.oid}")
    print(f"Wrote {SUMS.relative_to(ROOT)}: commit it.")
    print(f"Docker: --build-arg MODELS_REPO={args.repo} --build-arg MODELS_REV={info.oid}")


if __name__ == "__main__":
    main()
