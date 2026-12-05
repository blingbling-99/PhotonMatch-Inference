"""Generate a calibrated synthetic low-exposure image pair for a smoke test."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_demo(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    width, height = 512, 352
    focal = 420
    K = [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
    depths = (2.0, 3.1, 4.6)
    baseline = 0.08
    a = np.empty((height, width, 3), dtype=np.uint8)
    b = np.empty_like(a)
    boundaries = np.linspace(0, height, 4, dtype=int)
    for index, depth in enumerate(depths):
        top, bottom = boundaries[index:index + 2]
        band_height = bottom - top
        texture = rng.integers(9, 40, size=(12, 48, 3), dtype=np.uint8)
        band = cv2.resize(texture, (width, band_height), interpolation=cv2.INTER_CUBIC)
        for _ in range(115):
            xy = tuple(rng.integers([0, 0], [width, band_height]).tolist())
            color = tuple(rng.integers(14, 107, size=3).tolist())
            cv2.circle(band, xy, int(rng.integers(2, 9)), color, -1, cv2.LINE_AA)
        for j in range(5):
            cv2.putText(band, f"{index + 1}{j + 1}", (24 + j * 99, 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (66, 91, 112), 2, cv2.LINE_AA)
        warp = np.array([[1., 0., focal * baseline / depth], [0., 1., 0.]])
        a[top:bottom] = band
        b[top:bottom] = cv2.warpAffine(band, warp, (width, band_height), borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(str(out / "low_A.png"), a)
    cv2.imwrite(str(out / "low_B.png"), b)
    (out / "calibration.json").write_text(json.dumps({"K_A": K, "K_B": K}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/demo"))
    make_demo(parser.parse_args().out)
