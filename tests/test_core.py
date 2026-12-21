"""Unit, property, and adversarial tests for the Rust sense_core Python bindings."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

import sense_core

ASSETS_DIR = Path(__file__).resolve().parent.parent / "python" / "sense_mcp" / "assets"


class TestSenseCore(unittest.TestCase):
    def test_load_default_sbit_and_roundtrip(self):
        sbit_path = ASSETS_DIR / "default_controller.sbit"
        ctrl = sense_core.TernaryController.load_sbit(str(sbit_path))
        self.assertEqual(ctrl.packed_weight_bytes, 559)
        self.assertEqual(ctrl.in_dim, 80)
        self.assertEqual(ctrl.hidden_dim, 24)

        x = [0.05 * ((i % 7) - 3) for i in range(80)]
        p1 = ctrl.predict(x)
        self.assertTrue(0.0 <= p1 <= 1.0)

        raw = ctrl.to_sbit_bytes()
        ctrl2 = sense_core.TernaryController.from_sbit_bytes(raw)
        p2 = ctrl2.predict(x)
        self.assertAlmostEqual(p1, p2, places=3)

    def test_hostile_inputs_and_dim_validation(self):
        ctrl = sense_core.TernaryController.load_sbit(str(ASSETS_DIR / "default_controller.sbit"))
        with self.assertRaises(ValueError):
            sense_core.SenseCoreEngine(budget_bytes=4096, d_k=13)
        with self.assertRaises(ValueError):
            sense_core.SenseCoreEngine(budget_bytes=4096, d_k=128, codec="invalid")

        for budget in (0, 64, 192, 4096):
            eng = sense_core.SenseCoreEngine(budget_bytes=budget, d_k=128, controller=ctrl)
            self.assertLessEqual(eng.used_bytes(), budget)

            with self.assertRaises(ValueError):
                eng.write("bad_dim", 1, 2, float("inf"), [0.0] * 16, [0.0] * 76)
            with self.assertRaises(ValueError):
                eng.query([0.0] * 16, 1)

            for idx, val in enumerate((0.0, float("nan"), float("inf"), float("-inf"), 1e38)):
                dec, sc = eng.write(
                    f"hostile_{idx}",
                    idx + 1,
                    2,
                    float("nan"),
                    [val] * 128,
                    [val] * 76,
                    "payload",
                    "ref",
                )
                self.assertIn(dec, ("LOCK", "POINTERIZE", "EVICT"))
                self.assertTrue(np.isfinite(sc))
                self.assertLessEqual(eng.used_bytes(), budget)
                hits = eng.query([val] * 128, idx + 10)
                for h in hits:
                    self.assertTrue(np.isfinite(h["score"]))

    def test_snapshot_roundtrip_and_corruption_atomicity(self):
        ctrl = sense_core.TernaryController.load_sbit(str(ASSETS_DIR / "default_controller.sbit"))
        eng = sense_core.SenseCoreEngine(budget_bytes=4096, d_k=128, tau_noise_floor=0.0, controller=ctrl)
        rng = np.random.default_rng(42)

        for i in range(40):
            v = rng.normal(size=128).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            f = rng.normal(scale=0.2, size=76).astype(np.float32)
            src = i % 3
            lam = (0.08, 0.45, float("inf"))[src]
            eng.write(f"f_{i}", i + 1, src, lam, v.tolist(), f.tolist(), f"text_{i}", f"ref://{i}")
            self.assertLessEqual(eng.used_bytes(), 4096)

        snap = eng.save_snapshot_bytes()
        orig_used = eng.used_bytes()

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eng.snapshot"
            eng.save_snapshot(str(p))
            eng2 = sense_core.SenseCoreEngine(budget_bytes=4096, d_k=128, tau_noise_floor=0.0, controller=ctrl)
            eng2.load_snapshot(str(p))
            self.assertEqual(eng2.used_bytes(), orig_used)
            self.assertEqual(eng2.stats()["lock_count"], eng.stats()["lock_count"])
            self.assertEqual(eng2.stats()["ptr_count"], eng.stats()["ptr_count"])

        # Corrupted or truncated snapshot must fail without altering live state.
        with self.assertRaises(ValueError):
            eng.load_snapshot_bytes(snap[:-1])
        bad = bytearray(snap)
        bad[len(bad) // 2] ^= 0x10
        with self.assertRaises(ValueError):
            eng.load_snapshot_bytes(bytes(bad))
        self.assertEqual(eng.used_bytes(), orig_used)

    def test_fuzz_20k_ops_and_version_storm(self):
        eng = sense_core.SenseCoreEngine(budget_bytes=8192, d_k=128)
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(32, 128)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        zeros76 = [0.0] * 76

        # 1,000 updates to the same fact_id should not leak slots.
        for step in range(1, 1001):
            v = vecs[step & 31].tolist()
            eng.write("hot_key", step, 2, float("inf"), v, zeros76, f"v{step}", "ref")
            self.assertLessEqual(eng.used_bytes(), 8192)
        self.assertLessEqual(eng.stats()["lock_count"], 1)

        for step in range(1001, 21001):
            vi = int(rng.integers(0, 32))
            if rng.random() < 0.7:
                fid = f"k_{int(rng.integers(0, 200))}"
                src = int(rng.integers(0, 3))
                lam = (0.08, 0.45, float("inf"))[src]
                eng.write(fid, step, src, lam, vecs[vi].tolist(), zeros76, "p", "r")
            else:
                eng.query(vecs[vi].tolist(), step, 3)
            self.assertLessEqual(eng.used_bytes(), 8192)


if __name__ == "__main__":
    unittest.main()
