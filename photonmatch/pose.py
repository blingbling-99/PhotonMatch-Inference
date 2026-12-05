"""Run covariance-aware U on an inference packet and its release-grid calibration."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from . import covariance, relpose
from .coordinates import NATIVE_WH, REFERENCE_WH


class UniformUSAC:
    recoverPose = staticmethod(cv2.recoverPose)

    def __init__(self, seed, template):
        self.params = cv2.UsacParams()
        for name, value in template.items():
            setattr(self.params, name, value)
        self.params.randomGeneratorState = seed
        assert self.params.sampler == cv2.SAMPLING_UNIFORM

    def findEssentialMat(self, a, b, *, cameraMatrix, **_):
        assert np.array_equal(cameraMatrix, np.eye(3))
        return cv2.findEssentialMat(a, b, cameraMatrix, cameraMatrix, None, None, self.params)


class Events:
    def __init__(self):
        self.counts = Counter()

    def record(self, kind, backend, **details):
        self.counts[kind] += 1


def camera(K, end):
    return dict(K=np.asarray(K, dtype=np.float64), width=512, height=352,
                pixel_convention='integer_centres', domain_id='release512_'+end,
                distortion=[], image_domain='UNDISTORTED_PIXELS', model='PINHOLE_UNDISTORTED')


def solve_packet(packet, intrinsics):
    """Return directed A-to-B pose estimates for each draw and solver seed."""
    cv2.setNumThreads(1)
    template = json.loads(Path(__file__).with_name('solver_uniform.json').read_bytes())
    cams = [camera(intrinsics['K_'+end], end) for end in 'AB']
    jacobians = [np.diag(REFERENCE_WH/NATIVE_WH/np.diag(cam['K'])[:2]) for cam in cams]
    covariances = [packet.get('Sigma_'+end+'_augmented', packet['Sigma_'+end]) for end in 'AB']
    counts = packet.get('counts', np.full(len(packet['ids']), packet['ids'].shape[1]))
    solutions = []
    for draw, (ids, ab, cov_a, cov_b, n) in enumerate(zip(packet['ids'], packet['ab'], *covariances, counts, strict=True)):
        ab = ab[:n]
        release = (ab + .5) * np.tile(REFERENCE_WH, 2) / NATIVE_WH - .5
        keep = np.isfinite(release).all(axis=1)
        keep &= ((release >= -.5) & (release <= np.tile(REFERENCE_WH, 2) - .5)).all(axis=1)
        if 'overlap' in packet:
            keep &= np.isfinite(packet['overlap'][draw, :n])
        ids, cov_a, cov_b = (item[:n][keep] for item in (ids, cov_a, cov_b))
        # The initializer returns its mask and rays in ascending match-ID order.
        order = np.argsort(ids, kind='stable')
        ids, cov_a, cov_b = ids[order], cov_a[order], cov_b[order]
        xy = release[keep][order]
        points = [xy[:,i:i+2] for i in (0,2)]
        sigma = [np.einsum('ij,njk,lk->nil', jac, cov, jac)
                 for jac, cov in zip(jacobians, (cov_a,cov_b), strict=True)]
        for seed in (0,1,2):
            solver = relpose.RelativePoseSolver(Events(), backend=UniformUSAC(seed, template))
            solver.cfg = replace(solver.cfg, distanceThresh=float('inf'))
            estimate = solver.solve(ids, *points, *cams, seed)
            R, t = estimate['R'], estimate['t']
            info = dict(fallback=False, fallback_reason=None)
            if R is not None:
                rays = [np.c_[estimate['normalized_points_'+end], np.ones(len(ids))] for end in ('i','j')]
                R, t, info = covariance.refine(np.array(R), np.array(t), *rays, *sigma, estimate['ransac_mask'])
                R, t = R.tolist(), t.tolist()
            solutions.append(dict(draw_id=draw+1000, solver_seed=seed, R=R, t=t,
                                  status=estimate['status'], fallback=bool(info['fallback']),
                                  reason=info['fallback_reason'] or estimate['reason']))
    return solutions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('calibration', type=Path, help='JSON with 3×3 K_A and K_B, using integer pixel centers')
    parser.add_argument('--out', type=Path, default=Path('results/pose.json'))
    args = parser.parse_args()
    with np.load(args.packet, allow_pickle=False) as data:
        results = solve_packet(dict(data), json.loads(args.calibration.read_bytes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(f'Saved {len(results)} pose solves to {args.out}')


if __name__ == '__main__':
    main()
