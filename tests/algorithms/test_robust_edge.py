"""Regression tests for unified signed-offset robust boundary recovery."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from shardelix.reconstruction.common import Fragment
from shardelix.reconstruction.generator import generate
from shardelix.reconstruction.irregular.robust_edge import robust_edges
from shardelix.reconstruction.irregular.scan import _merge, _shape


class TestRobustEdgeRecovery(unittest.TestCase):
    def test_eroded_and_shadowed_wavy_recovery(self):
        src_path = Path(__file__).resolve().parents[2] / "data" / "examples" / "straight_texture.png"
        src = np.asarray(Image.open(src_path).convert("RGB"))
        # Resize to modest size for fast deterministic unit test
        pil = Image.fromarray(src)
        pil.thumbnail((320, 320), Image.Resampling.LANCZOS)
        src = np.asarray(pil)

        with tempfile.TemporaryDirectory() as td:
            case = Path(td) / "case"
            generate(src, case, 9, "wavy", seed=42, rotations=False)
            originals = {
                p.stem: np.asarray(Image.open(p).convert("RGBA"))
                for p in sorted((case / "pieces").glob("*.png"))
            }
            rng = np.random.default_rng(7)
            degraded = {}
            for name, im in originals.items():
                mask = ndi.binary_erosion(im[:, :, 3] > 0, structure=np.ones((3, 3), bool), iterations=3)
                out = np.zeros_like(im)
                gain = float(rng.uniform(0.75, 1.18))
                out[mask, :3] = np.clip(im[mask, :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)
                out[mask, 3] = 255
                degraded[name] = out

            names = sorted(degraded)
            pieces = [Fragment(n, degraded[n]) for n in names]
            shapes = [_shape(p, 2.0) for p in pieces]
            edges, diag = robust_edges(pieces, shapes)
            groups, _ = _merge(shapes, edges)

            self.assertEqual(len(groups[0]), 9)
            self.assertGreater(len(edges), 0)
            self.assertIn("selected_regimes", diag)


if __name__ == "__main__":
    unittest.main()
