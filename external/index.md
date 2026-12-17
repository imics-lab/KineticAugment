# external/

Third-party code that is not a dependency of `kinetic_augment`. Everything here except this file is
git-ignored.

| Item | Description |
|---|---|
| `hands23_detector/` | Hands23 hand-object detector (Cheng, Shan & Fouhey, NeurIPS 2023), MIT code, commit `1bc0f91` (2024-09-24) |
| `hands23_detector/model_weights/model_hands23.pth` | Hands23 weights (446 MiB, SHA-256 `b3d2ff966d8a19b991a3ce170e2d8f86040f614ef2edf4a55423288b278f723c`) |
| `detectron2/` | Detectron2 source, commit `247691a` (2026-10-27), built for CPU into `.venv-hands23` |
| `index.md` | This index |

## Setup (macOS, CPU)

Hands23 runs in its own venv so Detectron2 and its PyTorch never touch the project venv.

```bash
python3.11 -m venv .venv-hands23
.venv-hands23/bin/pip install torch torchvision opencv-python tqdm pillow parso
git clone https://github.com/EvaCheng-cty/hands23_detector.git external/hands23_detector
git clone https://github.com/facebookresearch/detectron2.git external/detectron2
MACOSX_DEPLOYMENT_TARGET=12.0 CC=clang CXX=clang++ \
  .venv-hands23/bin/pip install --no-build-isolation -e external/detectron2
mkdir -p external/hands23_detector/model_weights
curl -k -o external/hands23_detector/model_weights/model_hands23.pth \
  https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/model_weights/model_hands23.pth
shasum -a 256 external/hands23_detector/model_weights/model_hands23.pth   # compare with above
.venv-hands23/bin/python scripts/run_hands23.py --stride 1
```

`curl -k` is needed because the authors' server certificate had expired (2026-11-29). To make up
for the unverified download, `scripts/run_hands23.py` checks that the checkpoint loads with
`torch.load(weights_only=True)`, which refuses embedded code, and compare the hash.
Hands23 hard-codes `.cuda()`; the runner patches that to the CPU instead of editing their code.
Tested with PyTorch 2.15.0, torchvision 0.29.2, Python 3.11, Apple M5: about 0.7 s per frame on a
person crop.
