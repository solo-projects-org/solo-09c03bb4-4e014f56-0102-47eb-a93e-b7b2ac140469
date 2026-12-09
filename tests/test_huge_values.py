"""Regression tests for extreme-magnitude (≈1e308) finite trajectories.

Covers the task requirements:

* natural two-step episode with reported ``(r, V) = (1e308, 1e308)`` and
  ``(0, 1e308)`` yields first-step TD error / advantage / return estimate
  ``9e307`` / ``1.8e307`` / ``1.18e308`` (relative error <= 1e-12), whether
  the episode is submitted whole or as split fragments in either order;
* the original ending rules are preserved (natural bootstrap 0; truncated
  uses ``tail_value``);
* missing trajectory still reports ``pending`` (待算);
* a submission that pushes any computable final result outside the finite
  binary64 interface range is rejected with episode + global step numbers and
  leaves the previous fragments/status/values untouched (also across a
  snapshot restart and over HTTP);
* the HTTP responses are strict JSON with real numbers (never ``null`` for
  computed advantages).

Run:  python3 -m unittest tests.test_huge_values -v
or:   python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.gae import INTERFACE_FLOAT_MAX, compute_gae, evaluate_gae  # noqa: E402
from app.models import FragmentIn  # noqa: E402
from app.store import ResultOutOfRangeError, Store  # noqa: E402

HUGE = 1e308
REL_TOL = 1e-12

# Required reference values for the canonical natural two-step episode.
EXP_DELTA0 = 9e307
EXP_ADV0 = 1.8e307
EXP_RETURN0 = 1.18e308


def frag(start, rows, end=None):
    return FragmentIn(
        start_step=start,
        steps=[{"reward": r, "value": v} for r, v in rows],
        end=end,
    )


def assert_rel_close(testcase, got, expected, label):
    testcase.assertTrue(math.isfinite(got), f"{label} not finite: {got!r}")
    rel = abs(got - expected) / abs(expected)
    testcase.assertLessEqual(
        rel, REL_TOL, f"{label}={got!r} expected={expected!r} rel={rel:.3e}"
    )


class TestHugeGAEKernel(unittest.TestCase):
    def test_canonical_two_step_values(self):
        res = compute_gae([HUGE, 0.0], [HUGE, HUGE], 0.0)
        assert_rel_close(self, res[0].td_error, EXP_DELTA0, "delta0")
        assert_rel_close(self, res[0].advantage, EXP_ADV0, "advantage0")
        assert_rel_close(
            self, res[0].return_estimate, EXP_RETURN0, "return_estimate0"
        )
        # The last step cancels exactly: delta1 = A1 = -V1, R1 = A1 + V1 = 0.
        self.assertEqual(res[1].td_error, -HUGE)
        self.assertEqual(res[1].advantage, -HUGE)
        self.assertEqual(res[1].return_estimate, 0.0)

    def test_reordered_kernel_matches_plain_float_recurrence_at_normal_scale(self):
        r = [0.05, 0.08, 0.10, 0.15, 0.20, 1.0]
        v = [0.10, 0.18, 0.28, 0.42, 0.60, 1.20]
        res = compute_gae(r, v, 0.0)
        adv_next = 0.0
        v_next = 0.0
        for t in range(5, -1, -1):
            delta = r[t] + 0.9 * v_next - v[t]  # original reference order
            adv = delta + 0.7200000000000001 * adv_next
            self.assertAlmostEqual(res[t].td_error, delta, places=12)
            self.assertAlmostEqual(res[t].advantage, adv, places=12)
            adv_next = adv
            v_next = v[t]

    def test_truncated_huge_bootstrap_uses_tail_value(self):
        # One step, truncated with huge tail = V1 = 1e308.
        # delta = 0 + 0.9*1e308 - 1e308 = -1e307 ; A = delta ; R = A + V0.
        res = compute_gae([0.0], [HUGE], HUGE)
        assert_rel_close(self, res[0].td_error, -1e307, "trunc delta")
        assert_rel_close(self, res[0].advantage, -1e307, "trunc adv")
        assert_rel_close(
            self, res[0].return_estimate, 9e307, "trunc return"
        )

    def test_genuine_overflow_is_reported_as_violation(self):
        # r0=1e308, V0=0, V1=1e308, r1=0, natural.  The standalone TD error
        # delta0 is ~1.9e308 and genuinely leaves the binary64 range; the
        # exact replay keeps the later advantage/return cancellations in
        # range, so the authoritative violation is the td_error at step 0.
        _results, violations = evaluate_gae([HUGE, 0.0], [0.0, HUGE], 0.0)
        fields = {(v.index, v.field) for v in violations}
        self.assertIn((0, "td_error"), fields)
        for v in violations:
            self.assertFalse(math.isfinite(v.value))
        # The canonical in-range case must produce NO violations.
        _r, ok = evaluate_gae([HUGE, 0.0], [HUGE, HUGE], 0.0)
        self.assertEqual(ok, [])

    def test_spurious_intermediate_overflow_is_recovered(self):
        # r0=MAX, V0=-0.01*MAX makes the grouped (r-V) intermediate overflow
        # to inf in binary64, but the bounded discount term V1=-MAX cancels
        # most of it; the true final delta (~1.98e307) is representable and
        # must be recovered instead of raising a false rejection.
        maxf = sys.float_info.max
        results, violations = evaluate_gae(
            [maxf, 0.0], [-0.01 * maxf, -maxf], 0.0
        )
        self.assertEqual(violations, [])
        self.assertTrue(math.isfinite(results[0].td_error))
        self.assertTrue(math.isfinite(results[0].advantage))
        self.assertTrue(math.isfinite(results[0].return_estimate))

    def test_advantage_and_return_can_be_the_overflowing_fields(self):
        maxf = sys.float_info.max
        # Single natural step: A0 = delta = r - v.  r=MAX, v=-0.5MAX ->
        # A0 ~ 1.5MAX genuinely out of range (td_error and advantage).
        _r, viol_a = evaluate_gae([maxf], [-0.5 * maxf], 0.0)
        fields_a = {(v.index, v.field) for v in viol_a}
        self.assertIn((0, "td_error"), fields_a)
        self.assertIn((0, "advantage"), fields_a)

        # Two steps where delta/advantage stay finite but R0 = A0 + V0 crosses
        # the ceiling: r=[MAX,0], v=[1e308,1e308], natural bootstrap 0.
        _r2, viol_r = evaluate_gae([maxf, 0.0], [HUGE, HUGE], 0.0)
        fields_r = {(v.index, v.field) for v in viol_r}
        self.assertIn((0, "return_estimate"), fields_r)
        self.assertNotIn((0, "td_error"), fields_r)
        self.assertNotIn((0, "advantage"), fields_r)

    def test_interface_limit_is_binary64_max(self):
        self.assertEqual(INTERFACE_FLOAT_MAX, sys.float_info.max)


class TestHugeStoreSubmission(unittest.TestCase):
    def setUp(self):
        self.store = Store()

    def test_whole_episode_canonical(self):
        eid = "huge-whole"
        self.store.submit(
            eid, frag(0, [(HUGE, HUGE), (0.0, HUGE)], {"kind": "natural"})
        )
        q = self.store.query_fragment(eid, 0)
        self.assertEqual(q["status"], "computed")
        s0 = q["steps"][0]
        assert_rel_close(self, s0["td_error"], EXP_DELTA0, "delta0")
        assert_rel_close(self, s0["advantage"], EXP_ADV0, "advantage0")
        assert_rel_close(self, s0["return_estimate"], EXP_RETURN0, "return0")

    def test_split_head_first_then_tail(self):
        eid = "huge-split-head-first"
        self.store.submit(eid, frag(0, [(HUGE, HUGE)]))
        q_pending = self.store.query_fragment(eid, 0)
        self.assertEqual(q_pending["status"], "pending")
        self.assertEqual(q_pending["reason"], "episode_end_unknown")
        # The terminal two-step episode's second step arrives as its own slice.
        res = self.store.submit(
            eid, frag(1, [(0.0, HUGE)], {"kind": "natural"})
        )
        self.assertEqual(res["action"], "created")
        self.assertTrue(
            all(a["status"] == "computed" for a in res["affected_queries"])
        )
        q = self.store.query_fragment(eid, 0)
        self.assertEqual(q["status"], "computed")
        s0 = q["steps"][0]
        assert_rel_close(self, s0["td_error"], EXP_DELTA0, "delta0")
        assert_rel_close(self, s0["advantage"], EXP_ADV0, "advantage0")
        assert_rel_close(self, s0["return_estimate"], EXP_RETURN0, "return0")

    def test_split_tail_first_then_head(self):
        eid = "huge-split-tail-first"
        self.store.submit(
            eid, frag(1, [(0.0, HUGE)], {"kind": "natural"})
        )
        q_tail = self.store.query_fragment(eid, 1)
        self.assertEqual(q_tail["status"], "computed")
        self.assertEqual(q_tail["steps"][0]["return_estimate"], 0.0)
        self.store.submit(eid, frag(0, [(HUGE, HUGE)]))
        q = self.store.query_fragment(eid, 0)
        self.assertEqual(q["status"], "computed")
        s0 = q["steps"][0]
        assert_rel_close(self, s0["td_error"], EXP_DELTA0, "delta0")
        assert_rel_close(self, s0["advantage"], EXP_ADV0, "advantage0")
        assert_rel_close(self, s0["return_estimate"], EXP_RETURN0, "return0")

    def test_missing_trajectory_still_pending_with_huge_values(self):
        eid = "huge-gap-pending"
        # head [0,1) huge; tail [3,4) huge natural -> gap [1,3) missing.
        self.store.submit(eid, frag(0, [(HUGE, HUGE)]))
        self.store.submit(eid, frag(3, [(0.0, HUGE)], {"kind": "natural"}))
        q = self.store.query_fragment(eid, 0)
        self.assertEqual(q["status"], "pending")
        self.assertEqual(q["reason"], "gap_before_episode_end")
        self.assertEqual(q["compute"]["missing_ranges"], [[1, 3]])
        self.assertEqual(q["compute"]["required_raw_steps"], 4)
        # Pending rows still echo the raw finite r/V but no advantage.
        row = q["steps"][0]
        self.assertEqual(row["reward"], HUGE)
        self.assertEqual(row["value"], HUGE)
        self.assertIsNone(row["advantage"])

    def test_overflowing_correction_rejected_and_state_kept(self):
        eid = "huge-reject-correction"
        self.store.submit(eid, frag(0, [(0.1, 0.2)]))
        self.store.submit(
            eid, frag(1, [(0.0, HUGE)], {"kind": "natural"})
        )
        before = self.store.query_fragment(eid, 0)
        before_adv = before["steps"][0]["advantage"]
        self.assertEqual(before["fragment"]["revision"], 1)

        # Correct the head with r0=1e308, V0=0 while V1=1e308: the new delta0
        # is ~1.9e308 and cannot fit the interface range.
        with self.assertRaises(ResultOutOfRangeError) as cm:
            self.store.submit(eid, frag(0, [(HUGE, 0.0)]))
        err = cm.exception
        self.assertEqual(err.code, "result_out_of_range")
        self.assertEqual(err.extra["episode_id"], eid)
        self.assertIn(0, err.extra["step_numbers"])
        indices = {v["index"] for v in err.extra["out_of_range_steps"]}
        self.assertIn(0, indices)
        # Error body must be JSON-safe (no raw inf floats).
        for v in err.extra["out_of_range_steps"]:
            self.assertIsNone(v["value"])
            self.assertIn("inf", v["value_text"])

        # Pre-submission fragment / status / values are untouched.
        after = self.store.query_fragment(eid, 0)
        self.assertEqual(after["status"], "computed")
        self.assertEqual(after["fragment"]["revision"], 1)
        self.assertEqual(after["steps"][0]["reward"], 0.1)
        self.assertEqual(after["steps"][0]["value"], 0.2)
        self.assertEqual(after["steps"][0]["advantage"], before_adv)
        # The rejected range was never inserted as a new fragment either.
        ep = self.store.get_episode_dict(eid)
        self.assertEqual(sorted(f["start_step"] for f in ep["fragments"]), [0, 1])
        self.assertGreaterEqual(self.store.stats_dict()["submissions_rejected"], 1)

    def test_overflowing_gap_fill_rejected_and_gap_remains(self):
        eid = "huge-reject-gap"
        self.store.submit(eid, frag(0, [(HUGE, HUGE)]))
        self.store.submit(eid, frag(3, [(0.0, HUGE)], {"kind": "natural"}))
        with self.assertRaises(ResultOutOfRangeError) as cm:
            self.store.submit(
                eid, frag(1, [(HUGE, 0.0), (HUGE, 0.0)])
            )
        # The guard names the episode's global step numbers (0..3 affected).
        self.assertEqual(cm.exception.extra["episode_id"], eid)
        self.assertTrue(cm.exception.extra["step_numbers"])
        q = self.store.query_fragment(eid, 0)
        self.assertEqual(q["status"], "pending")
        self.assertEqual(q["compute"]["missing_ranges"], [[1, 3]])


class TestHugePersistenceRestart(unittest.TestCase):
    def test_rejected_write_does_not_survive_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.json")
            s1 = Store(persist_path=path)
            s1.submit(
                "huge-restart",
                frag(0, [(HUGE, HUGE), (0.0, HUGE)], {"kind": "natural"}),
            )
            s1.submit("ovf-restart", frag(0, [(0.1, 0.2)]))
            s1.submit(
                "ovf-restart", frag(1, [(0.0, HUGE)], {"kind": "natural"})
            )
            before = s1.query_fragment("ovf-restart", 0)["steps"][0]

            with self.assertRaises(ResultOutOfRangeError):
                s1.submit("ovf-restart", frag(0, [(HUGE, 0.0)]))

            # Restart from the atomic JSON snapshot.
            s2 = Store(persist_path=path)
            qh = s2.query_fragment("huge-restart", 0)
            self.assertEqual(qh["status"], "computed")
            s0 = qh["steps"][0]
            assert_rel_close(self, s0["td_error"], EXP_DELTA0, "restart delta0")
            assert_rel_close(self, s0["advantage"], EXP_ADV0, "restart adv0")
            assert_rel_close(
                self, s0["return_estimate"], EXP_RETURN0, "restart return0"
            )
            qo = s2.query_fragment("ovf-restart", 0)
            self.assertEqual(qo["fragment"]["revision"], 1)
            self.assertEqual(qo["steps"][0]["reward"], before["reward"])
            self.assertEqual(qo["steps"][0]["advantage"], before["advantage"])


class TestHugeHTTP(unittest.TestCase):
    """End-to-end through FastAPI TestClient (strict JSON responses)."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.main import app

        cls.client = TestClient(app)
        cls.tag = f"huge-http-{os.getpid()}"

    def _post(self, eid, body):
        return self.client.post(
            f"/api/episodes/{eid}/fragments", json=body
        )

    def test_whole_and_split_http_values_and_strict_json(self):
        # Whole submission.
        eid_whole = f"{self.tag}-whole"
        body = {
            "start_step": 0,
            "steps": [
                {"reward": HUGE, "value": HUGE},
                {"reward": 0.0, "value": HUGE},
            ],
            "end": {"kind": "natural"},
        }
        r = self._post(eid_whole, body)
        self.assertIn(r.status_code, (200, 201), r.text)
        self.assertEqual(r.json()["action"], "created")

        r = self.client.get(f"/api/episodes/{eid_whole}/fragments/0")
        self.assertEqual(r.status_code, 200, r.text)
        # Strict JSON: the raw wire body must not contain NaN/Infinity tokens.
        self.assertNotIn("NaN", r.text)
        self.assertNotIn("Infinity", r.text)
        q = r.json()
        self.assertEqual(q["status"], "computed")
        s0 = q["steps"][0]
        for key in ("td_error", "advantage", "return_estimate"):
            self.assertIsInstance(s0[key], (int, float))
            self.assertTrue(math.isfinite(s0[key]))
        assert_rel_close(self, s0["td_error"], EXP_DELTA0, "http delta0")
        assert_rel_close(self, s0["advantage"], EXP_ADV0, "http adv0")
        assert_rel_close(
            self, s0["return_estimate"], EXP_RETURN0, "http return0"
        )

        # Split submission, head first then terminal tail.
        eid_split = f"{self.tag}-split"
        r = self._post(
            eid_split,
            {"start_step": 0, "steps": [{"reward": HUGE, "value": HUGE}]},
        )
        self.assertEqual(r.status_code, 201, r.text)
        r = self.client.get(f"/api/episodes/{eid_split}/fragments/0")
        self.assertEqual(r.json()["status"], "pending")
        r = self._post(
            eid_split,
            {
                "start_step": 1,
                "steps": [{"reward": 0.0, "value": HUGE}],
                "end": {"kind": "natural"},
            },
        )
        self.assertIn(r.status_code, (200, 201), r.text)
        r = self.client.get(f"/api/episodes/{eid_split}/fragments/0")
        q = r.json()
        self.assertEqual(q["status"], "computed", r.text)
        s0 = q["steps"][0]
        assert_rel_close(self, s0["td_error"], EXP_DELTA0, "split http delta0")
        assert_rel_close(self, s0["advantage"], EXP_ADV0, "split http adv0")
        assert_rel_close(
            self, s0["return_estimate"], EXP_RETURN0, "split http return0"
        )
        # The trainer pull also carries real numbers, not nulls.
        r = self.client.get(f"/api/episodes/{eid_split}/advantages")
        self.assertEqual(r.status_code, 200, r.text)
        adv = r.json()
        self.assertTrue(all(f["status"] == "computed" for f in adv["fragments"]))
        for f in adv["fragments"]:
            for s in f.get("steps", []):
                for key in ("td_error", "advantage", "return_estimate"):
                    if key in s:
                        self.assertIsNotNone(s[key], f"{key} null in {s}")
                        self.assertTrue(math.isfinite(s[key]))

    def test_http_overflow_rejection_preserves_visible_state(self):
        eid = f"{self.tag}-reject"
        self._post(
            eid, {"start_step": 0, "steps": [{"reward": 0.1, "value": 0.2}]}
        )
        self._post(
            eid,
            {
                "start_step": 1,
                "steps": [{"reward": 0.0, "value": HUGE}],
                "end": {"kind": "natural"},
            },
        )
        before = self.client.get(f"/api/episodes/{eid}/fragments/0").json()
        before_adv = before["steps"][0]["advantage"]

        bad = {
            "start_step": 0,
            "steps": [{"reward": HUGE, "value": 0.0}],
        }
        r = self._post(eid, bad)
        self.assertEqual(r.status_code, 409, r.text)
        detail = r.json()["detail"]
        self.assertEqual(detail["code"], "result_out_of_range")
        self.assertEqual(detail["episode_id"], eid)
        self.assertIn(0, detail["step_numbers"])
        self.assertTrue(detail["out_of_range_steps"])
        # Message must name the episode and the step number(s).
        self.assertIn(eid, detail["message"])
        self.assertIn("0", detail["message"])

        # Existing query API still shows the pre-submission fragment/values.
        after = self.client.get(f"/api/episodes/{eid}/fragments/0")
        self.assertEqual(after.status_code, 200)
        q = after.json()
        self.assertEqual(q["status"], "computed")
        self.assertEqual(q["fragment"]["revision"], 1)
        self.assertEqual(q["steps"][0]["reward"], 0.1)
        self.assertEqual(q["steps"][0]["advantage"], before_adv)

        # Episode list / detail and trainer pull remain consistent.
        r = self.client.get(f"/api/episodes/{eid}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            sorted(f["start_step"] for f in r.json()["fragments"]), [0, 1]
        )
        r = self.client.get(f"/api/episodes/{eid}/advantages")
        self.assertEqual(r.status_code, 200)
        frags = {f["start_step"]: f for f in r.json()["fragments"]}
        self.assertEqual(frags[0]["status"], "computed")
        self.assertEqual(frags[0]["steps"][0]["reward"], 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
