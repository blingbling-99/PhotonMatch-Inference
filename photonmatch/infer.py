"""PhotonMatch inference for a 512×352 calibrated low-exposure pair."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from .coordinates import augment
from .head import ScalarRiskHead, predict_endpoints, run_ll

ROOT = Path(__file__).resolve().parents[1]
ROMA_SOURCE = ROOT / 'third_party/RoMaV2/src'
ROMA_URL = 'https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt'
ROMA_SHA = '1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7'
DINO_ID = 'facebookresearch/dinov3:adc254450203739c8149213a7a69d8d905b4fcfa'
SAMPLE_FAILURES = ('invalid multinomial distribution', 'probability tensor contains', 'cannot sample n_sample')
MATCHER_SHA = '28529db48bb283a1321bb499e6bb873c8e7736a5b1378ddaf64541e7dfb4ab29'


def verify_file(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch for {path}. Expected {expected}, got {actual}.')


def state_sha(model):
    hashes = {name: hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
              for name, v in model.state_dict().items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def load_model(base=ROOT/'external/romav2.0.1.pt', dino=ROOT/'external/dinov3'):
    """Restore and verify the released matcher and endpoint variance head."""
    base, dino = Path(base), Path(dino).resolve()
    verify_file(base, ROMA_SHA)
    if not (dino/'hubconf.py').is_file():
        raise ValueError('Pass a local checkout of the pinned DINOv3 source')
    if str(ROMA_SOURCE) not in sys.path:
        sys.path.insert(0, str(ROMA_SOURCE))
    from romav2 import RoMaV2
    from romav2 import local_correlation

    # The frozen evaluation used native PyTorch correlation and these TF32 settings.
    local_correlation.local_corr = None
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    load_local_hub = torch.hub.load

    def official_weight(url, *, map_location):
        assert url == ROMA_URL
        return torch.load(base, map_location=map_location, weights_only=True)

    def local_backbone(*, repo_or_dir, model, pretrained, weights, skip_validation):
        assert repo_or_dir == DINO_ID and model == 'dinov3_vitl16' and pretrained is False and weights is None
        return load_local_hub(str(dino), model, source='local', pretrained=False, weights=None)

    with patch.object(torch.hub, 'load_state_dict_from_url', official_weight), patch.object(torch.hub, 'load', local_backbone):
        model = RoMaV2().requires_grad_(False)
    assert (model.W_lr, model.H_lr, model.W_hr, model.H_hr, model.bidirectional) == (800,800,1280,1280,True)

    paths = ROOT/'weights'
    manifest = json.loads((paths/'manifest.json').read_bytes())

    def weights(name):
        path = paths/manifest[name]['file']
        verify_file(path, manifest[name]['sha256'])
        return load_file(str(path))

    params = dict(model.named_parameters())
    with torch.no_grad():
        for key, value in weights('brightcoord').items():
            parameter = params[key]
            assert parameter.shape == value.shape and parameter.dtype == value.dtype
            parameter.copy_(value)
    digest = state_sha(model)
    if digest != MATCHER_SHA:
        raise ValueError(f'Full matcher state differs from the published state: {digest}')
    head = ScalarRiskHead().to(next(model.parameters()).device).eval().requires_grad_(False)
    head.load_state_dict(weights('risk-head'), strict=True)
    return model, head, digest


def sample_seed(pair_id, draw):
    blob = json.dumps(['Dark3R', pair_id, 'LL', draw, 20261105], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], 'big') & 0x7fffffff


def capture_sample(model, prediction, seed):
    original = torch.multinomial
    choices = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        choices.append(result)
        return result

    with torch.random.fork_rng(), patch.object(torch, 'multinomial', capture):
        torch.manual_seed(seed)
        xy, confidence, pa, pb = model.sample(prediction, 256)
    first, second = choices
    ids, order = torch.sort(first[second], stable=True)
    return ids, xy[order], confidence[order], pa[order], pb[order]


def inverse_precision(precision):
    matrix = precision.detach().cpu().numpy().astype(np.float64)
    output = np.full_like(matrix, np.nan)
    finite = np.flatnonzero(np.isfinite(matrix).all((1,2)))
    values, vectors = np.linalg.eigh((matrix[finite] + matrix[finite].transpose(0,2,1))/2)
    positive = (values > 0).all(1)
    output[finite[positive]] = np.einsum('nik,nk,njk->nij', vectors[positive],
                                        1/np.maximum(values[positive], 1e-12), vectors[positive])
    return output


def read_image(path):
    with Image.open(path) as image:
        if image.size != (512,352):
            raise ValueError(f'{path} must use the 512×352 release pixel grid')
        return np.array(image.convert('RGB'))


@torch.inference_mode()
def infer(model, head, a, b, seeds):
    prediction, hidden = run_ll(model, a, b)
    rows, failures = [], []
    for seed in seeds:
        try:
            ids, xy, confidence, pa, pb = capture_sample(model, prediction, seed)
        except RuntimeError as error:
            if not any(reason in str(error) for reason in SAMPLE_FAILURES):
                raise
            rows.append(None)
            failures.append(str(error))
            continue
        failures.append('')
        native_xy = (xy.double().cpu().numpy() + 1) * 640 - .5
        output = dict(ids=ids.cpu().numpy(), ab=native_xy, overlap=confidence.cpu().numpy(),
                      Sigma_A=inverse_precision(pa), Sigma_B=inverse_precision(pb))
        rows.append(output)
    fields = dict(ids=((), np.int64), ab=((4,), np.float64), overlap=((), np.float32),
                  Sigma_A=((2,2), np.float64), Sigma_B=((2,2), np.float64))
    for end in 'AB':
        fields['t_'+end] = ((), np.float32)
        fields['Sigma_'+end+'_augmented'] = ((2,2), np.float64)
    packet = {key: np.full((len(rows), 256, *shape), -1 if key == 'ids' else np.nan, dtype=dtype)
              for key, (shape, dtype) in fields.items()}
    counts = np.zeros(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        if row is not None:
            counts[i] = len(row['ids'])
            for key, value in row.items():
                packet[key][i,:counts[i]] = value
    valid = np.arange(256)[None, :] < counts[:, None]
    if valid.any():
        ordered_ids = torch.as_tensor(packet['ids'][valid], device=next(head.parameters()).device)
        for end, value in zip('AB', predict_endpoints(head, prediction, hidden, ordered_ids), strict=True):
            risk = value.cpu().numpy()
            if not np.isfinite(risk).all() or (risk < 0).any():
                raise ValueError('Variance head produced an invalid value')
            packet['t_'+end][valid] = risk
            packet['Sigma_'+end+'_augmented'][valid] = augment(packet['Sigma_'+end][valid], risk)
    return dict(**packet, counts=counts, failures=np.asarray(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-weights', type=Path, default=ROOT/'external/romav2.0.1.pt')
    parser.add_argument('--dinov3', type=Path, default=ROOT/'external/dinov3')
    parser.add_argument('--verify-state', action='store_true', help='Load the model and verify its weights without image forward.')
    parser.add_argument('--image-a', type=Path)
    parser.add_argument('--image-b', type=Path)
    parser.add_argument('--pair-id', help='Original paper pair ID for the 16 archived match draws.')
    parser.add_argument('--output', type=Path, default=Path('results/pair.npz'))
    args = parser.parse_args()
    if not args.verify_state and (not args.image_a or not args.image_b):
        parser.error('Both low-exposure images are required for inference')
    if not args.verify_state and not torch.cuda.is_available():
        parser.error('Full-resolution image inference requires a CUDA device')
    model, head, digest = load_model(args.base_weights, args.dinov3)
    print(f'Verified PhotonMatch matcher state {digest}')
    if args.verify_state:
        return
    seeds = [sample_seed(args.pair_id, draw) for draw in range(1000,1016)] if args.pair_id else [0]
    packet = infer(model, head, read_image(args.image_a), read_image(args.image_b), seeds)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, seeds=seeds, **packet)
    print(f'Saved {len(seeds)} draws to {args.output}')


if __name__ == '__main__':
    main()
