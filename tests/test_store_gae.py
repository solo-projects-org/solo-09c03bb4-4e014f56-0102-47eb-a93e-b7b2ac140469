"""Unit tests for GAE math and the fragment store invariants (stdlib unittest).

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.gae import GAMMA, LAMBDA, compute_gae  # noqa: E402
from app.models import FragmentIn  # noqa: E402
from app.store import ConflictError, NotFoundError, Store  # noqa: E402


def frag(start, rows, end=None):
    return FragmentIn(
        start_step=start,
        steps=[{"reward": r, "value": v} for r, v in rows],
        end=end,
    )


class TestGAEMath(unittest.TestCase):
    def test_hand_computed_natural(self):
        # T=3, r=[1,0,0], v=[.5,.5,.5], bootstrap 0 (natural).
        res = compute_gae([1.0, 0.0, 0.0], [0.5, 0.5, 0.5], 0.0)
        self.assertAlmostEqual(res[2].td_error, -0.5, places=15)
        self.assertAlmostEqual(res[2].advantage, -0.5, places=15)
        self.assertAlmostEqual(res[1].td_error, -0.05, places=15)
        self.assertAlmostEqual(res[1].advantage, -0.41, places=15)
        self.assertAlmostEqual(res[0].td_error, 0.95, places=15)
        self.assertAlmostEqual(res[0].advantage, 0.6548, places=15)
        # return estimate = A + V
        self.assertAlmostEqual(res[0].return_estimate, 0.6548 + 0.5, places=15)

    def test_truncated_bootstrap_propagates(self):
        # Single step: delta = r + gamma*boot - v ; A = delta (A_T=0).
        res = compute_gae([0.2], [0.3], 0.7)
        expected_delta = 0.2 + 0.9 * 0.7 - 0.3
        self.assertAlmostEqual(res[0].td_error, expected_delta, places=15)
        self.assertAlmostEqual(res[0].advantage, expected_delta, places=15)

    def test_decay_constant(self):
        self.assertEqual(GAMMA, 0.9)
        self.assertEqual(LAMBDA, 0.8)
        self.assertAlmostEqual(GAMMA * LAMBDA, 0.72, places=15)

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            compute_gae([float("nan")], [0.0], 0.0)
        with self.assertRaises(ValueError):
            compute_gae([0.0], [float("inf")], 0.0)

    def test_empty(self):
        self.assertEqual(compute_gae([], [], 0.0), [])


class TestStoreFlow(unittest.TestCase):
    def setUp(self):
        self.store = Store()

    def test_out_of_order_pending_then_computed(self):
        eid = "ep"
        # tail [4,6) natural first
        self.store.submit(eid, frag(4, [(0.2, 0.6), (1.0, 1.2)], {"kind": "natural"}))
        q_tail = self.store.query_fragment(eid, 4)
        self.assertEqual(q_tail["status"], "computed")
        self.assertEqual(q_tail["bootstrap_value"], 0.0)
        self.assertEqual(q_tail["compute"]["read_raw_steps"], 2)

        # head [0,2)
        self.store.submit(eid, frag(0, [(0.05, 0.1), (0.08, 0.18)]))
        q_head = self.store.query_fragment(eid, 0)
        self.assertEqual(q_head["status"], "pending")
        self.assertEqual(q_head["reason"], "gap_before_episode_end")
        self.assertEqual(q_head["compute"]["missing_ranges"], [[2, 4]])
        self.assertEqual(q_head["compute"]["required_raw_steps"], 6)

        # middle fills gap
        self.store.submit(eid, frag(2, [(0.1, 0.28), (0.15, 0.42)]))
        q_head = self.store.query_fragment(eid, 0)
        self.assertEqual(q_head["status"], "computed")
        self.assertEqual(q_head["compute"]["read_raw_steps"], 6)
        self.assertEqual([s["index"] for s in q_head["steps"]], [0, 1])
        # independent expectation for A0
        r = [0.05, 0.08, 0.10, 0.15, 0.20, 1.0]
        v = [0.10, 0.18, 0.28, 0.42, 0.60, 1.20]
        adv = [0.0] * 6
        an = 0.0
        vn = 0.0
        for t in range(5, -1, -1):
            d = r[t] + 0.9 * vn - v[t]
            a = d + 0.72 * an
            adv[t] = a
            an = a
            vn = v[t]
        self.assertAlmostEqual(q_head["steps"][0]["advantage"], adv[0], places=12)

    def test_overlap_rejected_and_state_kept(self):
        eid = "ep2"
        self.store.submit(eid, frag(0, [(0.1, 0.2), (0.2, 0.3)]))
        with self.assertRaises(ConflictError) as cm:
            self.store.submit(eid, frag(1, [(0.9, 0.9)] * 2))
        self.assertEqual(cm.exception.code, "overlap")
        ep = self.store.get_episode_dict(eid)
        self.assertEqual([f["start_step"] for f in ep["fragments"]], [0])
        self.assertEqual(ep["fragments"][0]["steps"][0]["reward"], 0.1)
        self.assertEqual(self.store.stats_dict()["submissions_rejected"], 1)

    def test_beyond_end_rejected(self):
        eid = "ep3"
        self.store.submit(eid, frag(0, [(0.1, 0.2)] * 2, {"kind": "natural"}))  # T=2
        with self.assertRaises(ConflictError) as cm:
            self.store.submit(eid, frag(2, [(0.1, 0.2)]))
        self.assertEqual(cm.exception.code, "beyond_end")
        self.assertEqual(len(self.store.get_episode_dict(eid)["fragments"]), 1)

    def test_same_range_correction_cascades(self):
        eid = "ep4"
        self.store.submit(eid, frag(0, [(0.1, 0.2), (0.1, 0.2)]))
        self.store.submit(eid, frag(2, [(0.2, 0.3), (1.0, 0.4)], {"kind": "natural"}))
        before = self.store.query_fragment(eid, 0)["steps"][0]["advantage"]
        # correct terminal fragment by exact original range, change final reward
        res = self.store.submit(
            eid,
            frag(2, [(0.2, 0.3), (2.0, 0.4)], {"kind": "natural"}),
        )
        self.assertEqual(res["action"], "corrected")
        self.assertEqual(res["fragment"]["revision"], 2)
        after = self.store.query_fragment(eid, 0)["steps"][0]["advantage"]
        self.assertNotAlmostEqual(before, after)
        # terminal slice itself reflects new reward
        tail = self.store.query_fragment(eid, 2)
        self.assertAlmostEqual(tail["steps"][1]["reward"], 2.0)

    def test_put_explicit_correction_requires_original_range(self):
        eid = "ep5"
        self.store.submit(eid, frag(0, [(0.1, 0.2), (0.2, 0.3)]))
        with self.assertRaises(ConflictError) as cm:
            self.store.submit(eid, frag(0, [(0.1, 0.2)]), explicit_correct=True)
        self.assertEqual(cm.exception.code, "range_mismatch")
        with self.assertRaises(NotFoundError):
            self.store.submit(eid, frag(9, [(0.1, 0.2)]), explicit_correct=True)

    def test_truncated_uses_tail_value_and_correction_updates_bootstrap(self):
        eid = "ep6"
        self.store.submit(eid, frag(0, [(0.1, 0.3), (0.1, 0.4)]))
        self.store.submit(
            eid, frag(2, [(0.1, 0.45), (0.05, 0.5)],
                      {"kind": "truncated", "tail_value": 0.37}))
        q = self.store.query_fragment(eid, 0)
        self.assertAlmostEqual(q["bootstrap_value"], 0.37)
        self.store.submit(
            eid, frag(2, [(0.1, 0.45), (0.05, 0.5)],
                      {"kind": "truncated", "tail_value": 0.61}))
        q2 = self.store.query_fragment(eid, 0)
        self.assertAlmostEqual(q2["bootstrap_value"], 0.61)

    def test_unknown_episode_query_404(self):
        with self.assertRaises(NotFoundError):
            self.store.query_fragment("nope", 0)

    def test_snapshot_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.json")
            s1 = Store(persist_path=path)
            s1.submit("ep", frag(0, [(0.1, 0.2)], {"kind": "natural"}))
            self.assertTrue(os.path.exists(path))
            s2 = Store(persist_path=path)
            ep = s2.get_episode_dict("ep")
            self.assertEqual(ep["length"], 1)
            q = s2.query_fragment("ep", 0)
            self.assertEqual(q["status"], "computed")
            self.assertEqual(q["bootstrap_value"], 0.0)


class TestAPIRoutes(unittest.TestCase):
    def test_app_end_to_end(self):
        from fastapi.testclient import TestClient
        from app.main import app

        with TestClient(app) as c:
            r = c.get("/api/health")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["gamma"], 0.9)
            r = c.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("分片 GAE", r.text)
            r = c.post("/api/examples/load?dataset=gap")
            self.assertEqual(r.status_code, 200)
            gap = r.json()["gap"]
            self.assertIsNotNone(gap["missing_fragment"])
            # head is pending
            r = c.get("/api/episodes/arm-grasp-gap-demo/fragments/0")
            self.assertEqual(r.json()["status"], "pending")
            # patch gap
            p = gap["missing_fragment"]
            r = c.post("/api/episodes/arm-grasp-gap-demo/fragments", json=p)
            self.assertIn(r.status_code, (200, 201))
            r = c.get("/api/episodes/arm-grasp-gap-demo/fragments/0")
            self.assertEqual(r.json()["status"], "computed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
