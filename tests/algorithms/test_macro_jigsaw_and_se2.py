"""Regression tests for hierarchical macro-jigsaw, 3x3 MGC, native reciprocal links, and SE(2) pose-graph sync."""
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from shardelix import native_core
from shardelix.reconstruction.common import Fragment, Pose, load_fragments, read_source
from shardelix.reconstruction.evaluation import evaluate
from shardelix.reconstruction.generator import generate
from shardelix.reconstruction.irregular.macro_jigsaw import solve_macro_jigsaw
from shardelix.reconstruction.irregular.scan import _refine_scan_component, _shape, rotation
from shardelix.reconstruction.tiles.consensus import solve_consensus_grid
from shardelix.reconstruction.tiles.links import _loop_votes_reference, reciprocal_links


class MacroJigsawAndSE2Tests(unittest.TestCase):
    def test_macro_jigsaw_flat_background_document_blind(self):
        src = read_source(Path("data/examples/text_document.png"), 384)
        with tempfile.TemporaryDirectory() as t:
            case_dir = Path(t) / "case"
            generate(src, case_dir, 16, "jigsaw", 42, True)
            pieces = load_fragments(case_dir / "pieces")
            away = Path(t) / "hidden"
            (case_dir / "evaluation").rename(away)
            poses, diag = solve_macro_jigsaw(pieces, src.shape[:2], rotations=True)
            truth = {
                k: Pose(**v)
                for k, v in json.loads((away / "ground_truth.json").read_text())["poses"].items()
            }
            metrics = evaluate(pieces, poses, truth, src.shape[:2], allow_global_rotation=True)
            self.assertEqual(diag["algorithm"], "macro-jigsaw-v15")
            self.assertGreaterEqual(len(poses), 12)
            self.assertGreaterEqual(metrics["adjacency_f1"], 0.75)
            self.assertEqual(metrics["collision_pixels"], 0)

    def test_mgc3_covariance_grid_consensus_blind(self):
        src = read_source(Path("data/examples/straight_texture.png"), 360)
        with tempfile.TemporaryDirectory() as t:
            case_dir = Path(t) / "case"
            meta = generate(src, case_dir, 36, "grid", 77, True)
            pieces = load_fragments(case_dir / "pieces")
            away = Path(t) / "hidden"
            (case_dir / "evaluation").rename(away)
            poses, diag = solve_consensus_grid(
                pieces, src.shape[:2], tuple(meta["grid"]), True, metric="mgc3", depth=3
            )
            truth = {
                k: Pose(**v)
                for k, v in json.loads((away / "ground_truth.json").read_text())["poses"].items()
            }
            metrics = evaluate(pieces, poses, truth, src.shape[:2], allow_global_rotation=True)
            self.assertTrue(metrics["pass_95"], metrics)
            self.assertEqual(metrics["collision_pixels"], 0)
            self.assertEqual(len(poses), 36)

    def test_reciprocal_links_native_python_parity(self):
        rng = np.random.default_rng(123)
        m, keep = 64, 6
        idx = rng.integers(0, m, size=(m, keep), dtype=np.int32)
        # Ensure known reciprocal best-buddies and a 2x2 closed loop
        idx[0, 0], idx[4, 0] = 4, 0
        idx[1, 0], idx[8, 0] = 8, 1
        idx[5, 0], idx[12, 0] = 12, 5
        idx[9, 0], idx[15, 0] = 15, 9
        costs = np.sort(rng.uniform(0.2, 3.0, size=(m, keep)).astype(np.float32), axis=1)
        margin = ((costs[:, 1] - costs[:, 0]) / np.maximum(costs[:, 1], 1e-6)).astype(np.float32)
        links = reciprocal_links(idx, costs, None, margin)
        self.assertTrue(len(links) > 0)
        if native_core._lib is not None and hasattr(native_core._lib, "fl_reciprocal_links"):
            support = _loop_votes_reference(idx)
            raw = native_core.reciprocal_links(idx, support, margin)
            self.assertIsNotNone(raw)
            self.assertEqual(len(raw), len(links))
            for (_, a1, b1, _, lp1), row in zip(links, raw):
                self.assertEqual((a1, b1, lp1), (int(row[0]), int(row[1]), int(row[2])))

    def test_se2_scan_pose_graph_eliminates_loop_drift(self):
        rgba = np.full((32, 32, 4), 220, dtype=np.uint8)
        shapes = [_shape(Fragment(f"p{i}", rgba.copy()), step=2.0) for i in range(4)]
        true_poses = {
            0: (np.eye(2), np.array([0.0, 0.0])),
            1: (np.eye(2), np.array([40.0, 0.0])),
            2: (np.eye(2), np.array([40.0, 40.0])),
            3: (np.eye(2), np.array([0.0, 40.0])),
        }
        # Spanning-tree estimate with accumulated angular + translational drift on nodes 2 & 3
        drifted = {
            0: (np.eye(2), np.array([0.0, 0.0])),
            1: (rotation(0.03), np.array([40.4, 0.8])),
            2: (rotation(0.07), np.array([39.1, 41.6])),
            3: (rotation(-0.06), np.array([-1.4, 39.2])),
        }
        candidates = []
        for i, j in [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)]:
            Ri, ti = true_poses[i]
            Rj, tj = true_poses[j]
            R_ij = Ri.T @ Rj
            t_ij = Ri.T @ (tj - ti)
            candidates.append((30.0, i, j, R_ij, t_ij, {"loop_support": 2}))
        refined, did_refine = _refine_scan_component(shapes, drifted, candidates)
        self.assertTrue(did_refine)
        for k in range(1, 4):
            R_est, t_est = refined[k]
            ang_err = abs(math.atan2(R_est[1, 0], R_est[0, 0]))
            pos_err = float(np.linalg.norm(t_est - true_poses[k][1]))
            self.assertLess(ang_err, 0.01)
            self.assertLess(pos_err, 0.5)


if __name__ == "__main__":
    unittest.main()
