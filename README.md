<h1 align="center">PhotonMatch</h1>
<p align="center"><strong>Learning Reliable Correspondences from Cross-Exposure Supervision for Low-Light Relative Pose Estimation</strong></p>
<p align="center"><strong>Shanshan Liu</strong><br>Harbin Engineering University</p>
<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#outputs">Outputs</a>
</p>

PhotonMatch matches two calibrated low-exposure images. It predicts a variance increment for each correspondence endpoint and uses the augmented covariances to refine the relative pose. The inference release contains the paper's final BrightCoord refiner and endpoint variance head.

## Installation

Use Linux, Python 3.11, and a CUDA-capable NVIDIA GPU. The reference environment used an RTX 5090 with PyTorch 2.11.0 and CUDA 12.8.

```bash
git clone https://github.com/blingbling-99/PhotonMatch-Inference.git
cd PhotonMatch-Inference
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Checkpoints

| Checkpoint | Role |
| --- | --- |
| [BrightCoord](weights/brightcoord.safetensors) | Cross-exposure-trained matcher refiner |
| [Endpoint variance head](weights/risk-head.safetensors) | Predicts how much variance to add at each match endpoint |
| [RoMaV2 v2.0.1](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1) | Upstream base checkpoint used to restore the frozen matcher |

The two PhotonMatch files are included in the clone. Their SHA-256 hashes are in the [weight manifest](weights/manifest.json). Download the official base checkpoint and check out the pinned DINOv3 source.

```bash
mkdir -p external
curl --fail --location --retry 3 \
  https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt \
  --output external/romav2.0.1.pt
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout --detach adc254450203739c8149213a7a69d8d905b4fcfa
python -m photonmatch.infer --verify-state
```

The RoMaV2 checkpoint and PhotonMatch tensors are verified at load time. RoMaV2 supplies the backbone tensors through its checkpoint.

## Inference

Run the following commands from the repository root for a synthetic calibrated smoke test.

```bash
python examples/make_demo.py
python -m photonmatch.infer \
  --image-a results/demo/low_A.png --image-b results/demo/low_B.png \
  --output results/demo/matches.npz
python -m photonmatch.pose \
  results/demo/matches.npz results/demo/calibration.json --out results/demo/pose.json
```

For your own pair, supply two undistorted **512 × 352 RGB** images and a `calibration.json` with two 3 × 3 intrinsic matrices under `K_A` and `K_B`. Express both matrices on the input image grid, with integer-coordinate pixel centers. When resizing an undistorted image using a half-pixel mapping, transform its intrinsic matrix with the same mapping. The pose command runs on CPU.

The default matches one draw using seed 0. Pass `--pair-id` with an original paper pair ID to recover that pair's 16 sampling seeds. Use `--base-weights` or `--dinov3` for assets stored outside the default `external/` directory.

## Outputs

- `matches.npz` contains the ordered match IDs, confidence, endpoint coordinates and covariances in the native 1280 × 1280 grid, and the learned per-endpoint variance increments in squared input pixels. For visualizing match coordinates on the input, apply `(xy + 0.5) * [512, 352] / 1280 - 0.5` to each endpoint. Use `counts` to identify valid rows in each draw.
- `pose.json` gives the directed transform from camera A to camera B for solver seeds 0, 1, and 2. Rotation `R` and translation direction `t` follow `x_B = R x_A + t` up to scale. Each estimate includes its solver and fallback status.

## Acknowledgements

PhotonMatch builds on [RoMaV2](https://github.com/Parskatt/RoMaV2) at release v2.0.1. The bundled RoMaV2 source retains its [MIT license](third_party/RoMaV2/LICENSE). [DINOv3](https://github.com/facebookresearch/dinov3) is downloaded separately under its [upstream license](https://github.com/facebookresearch/dinov3/blob/adc254450203739c8149213a7a69d8d905b4fcfa/LICENSE.md).
