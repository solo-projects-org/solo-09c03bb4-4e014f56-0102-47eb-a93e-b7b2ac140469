#!/usr/bin/env python3
"""分片 GAE 结果 vs CPU PyTorch 整回合 float64 参考的逐步数值核对。

用法：
    # 1) 进程内 FastAPI TestClient（无需先启动服务，本机已装 torch CPU）
    python3 scripts/verify_gae_torch.py

    # 2) 对已运行的服务（本地 uvicorn 或 docker compose 的 web）打真实 HTTP
    python3 scripts/verify_gae_torch.py --base-url http://127.0.0.1:8000
    python3 scripts/verify_gae_torch.py --base-url http://web:8000 --json-out reports/verify.json

核对内容：
  * 乱序提交 + 缺口补片后，服务端按片返回的逐步 advantage；
  * 两种结束（natural -> bootstrap 0；truncated -> 末段 tail_value）；
  * 同范围更正末段后，前段查询按新数据重算的结果；
  * 与 ``torch.float64`` CPU 整回合反向 GAE 参考逐步骤比较，要求最大绝对差 <= 1e-9。

退出码：全部场景通过为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

# Allow running directly from a checkout: python3 scripts/verify_gae_torch.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import examples as ex  # noqa: E402
from app.gae import GAMMA, LAMBDA  # noqa: E402

TOL = 1e-9


# ---------------------------------------------------------------------------
# CPU PyTorch full-episode float64 reference
# ---------------------------------------------------------------------------


def torch_gae_reference(
    rewards: list[float],
    values: list[float],
    bootstrap_value: float,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> dict[str, list[float]]:
    """Full-episode GAE with torch CPU tensors in float64.

    Mirrors the spec recurrence exactly:
        delta_t = r_t + gamma * v_{t+1} - v_t
        A_t     = delta_t + (gamma*lambda) * A_{t+1}
    """
    import torch  # imported lazily so the script's --help / docs stay light

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    r = torch.tensor([float(x) for x in rewards], dtype=torch.float64)
    v = torch.tensor([float(x) for x in values], dtype=torch.float64)
    t_len = r.numel()
    decay = float(gamma) * float(lam)

    delta = torch.zeros(t_len, dtype=torch.float64)
    adv = torch.zeros(t_len, dtype=torch.float64)

    next_value = torch.tensor(float(bootstrap_value), dtype=torch.float64)
    adv_next = torch.tensor(0.0, dtype=torch.float64)
    g = torch.tensor(float(gamma), dtype=torch.float64)
    d = torch.tensor(decay, dtype=torch.float64)

    for t in range(t_len - 1, -1, -1):
        dt = r[t] + g * next_value - v[t]
        at = dt + d * adv_next
        delta[t] = dt
        adv[t] = at
        next_value = v[t]
        adv_next = at

    return {
        "advantage": [float(x) for x in adv.tolist()],
        "td_error": [float(x) for x in delta.tolist()],
    }


def bootstrap_of(end_payload: dict[str, Any] | None) -> float:
    if end_payload is None:
        raise ValueError("reference episode has no end marker")
    if end_payload["kind"] == "natural":
        return 0.0
    return float(end_payload["tail_value"])


# ---------------------------------------------------------------------------
# Transport adapters (TestClient or real HTTP)
# ---------------------------------------------------------------------------


class Transport:
    def get(self, path: str) -> tuple[int, Any]:
        raise NotImplementedError

    def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        raise NotImplementedError


class TestClientTransport(Transport):
    def __init__(self) -> None:
        from fastapi.testclient import TestClient
        from app.main import app

        self.client = TestClient(app)

    def get(self, path: str) -> tuple[int, Any]:
        r = self.client.get(path)
        return r.status_code, r.json()

    def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        r = self.client.post(path, json=body)
        return r.status_code, r.json()


class HttpTransport(Transport):
    def __init__(self, base_url: str) -> None:
        import httpx

        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)

    def get(self, path: str) -> tuple[int, Any]:
        r = self.client.get(path)
        return r.status_code, r.json() if r.text else None

    def post(self, path: str, body: Any = None) -> tuple[int, Any]:
        r = self.client.post(path, json=body)
        return r.status_code, r.json() if r.text else None


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------


def collect_shard_advantages(
    tr: Transport, episode_id: str, spec: ex.ExampleEpisode
) -> tuple[dict[int, float], dict[int, float], list[dict[str, Any]]]:
    """Query every stored fragment; return maps index -> advantage / delta."""
    adv_map: dict[int, float] = {}
    delta_map: dict[int, float] = {}
    meta: list[dict[str, Any]] = []
    for frag in spec.fragments:
        code, q = tr.get(f"/api/episodes/{episode_id}/fragments/{frag.start}")
        if code != 200 or q.get("status") != "computed":
            raise AssertionError(
                f"expected computed fragment [{frag.start},{frag.end_step}) "
                f"got HTTP {code}: {json.dumps(q, ensure_ascii=False)[:400]}"
            )
        for s in q["steps"]:
            adv_map[int(s["index"])] = float(s["advantage"])
            delta_map[int(s["index"])] = float(s["td_error"])
        meta.append(
            {
                "range": q["fragment"]["range"],
                "ingest_read_raw_steps": q["ingest"]["read_raw_steps"],
                "query_read_raw_steps": q["compute"]["read_raw_steps"],
                "bootstrap_value": q["bootstrap_value"],
            }
        )
    return adv_map, delta_map, meta


def compare_maps(
    shard: dict[int, float], ref: list[float], label: str
) -> dict[str, Any]:
    assert sorted(shard) == list(range(len(ref))), (
        f"{label}: shard indices {sorted(shard)} != full 0..{len(ref) - 1}"
    )
    diffs = [abs(shard[i] - ref[i]) for i in range(len(ref))]
    max_diff = max(diffs)
    worst = max(range(len(ref)), key=lambda i: diffs[i])
    return {
        "label": label,
        "steps": len(ref),
        "max_abs_diff": max_diff,
        "worst_step": worst,
        "worst_abs_diff": diffs[worst],
        "passes_tol_1e9": max_diff <= TOL,
        "per_step_diff": diffs,
    }


def run_scenario(tr: Transport, spec: ex.ExampleEpisode, run_tag: str) -> dict[str, Any]:
    eid = f"verify-{spec.episode_id}-{run_tag}"
    result: dict[str, Any] = {"episode_id": eid, "spec_id": spec.episode_id, "phases": []}

    # ---- Phase 1: scrambled arrival, exercising the gap/pending rule ------
    if spec.gap_fragment_index is not None:
        # Submit everything except the designated gap patch (in scrambled order).
        for p in spec.gapped_payloads():
            code, body = tr.post(f"/api/episodes/{eid}/fragments", p)
            assert code in (200, 201), f"seed submit failed {code}: {body}"
        head_start = spec.fragments[0].start
        code, q = tr.get(f"/api/episodes/{eid}/fragments/{head_start}")
        assert code == 200 and q["status"] == "pending", (
            f"expected pending head fragment before gap fill, got {code} {q.get('status')}"
        )
        assert q["compute"]["missing_ranges"], "expected reported missing ranges"
        pending_ok = True
        # Fill the gap with the withheld fragment.
        missing = spec.missing_fragment()
        assert missing is not None
        code, body = tr.post(f"/api/episodes/{eid}/fragments", missing.payload())
        assert code in (200, 201), f"gap patch failed {code}: {body}"
    else:
        pending_ok = None
        for p in spec.ordered_payloads():
            code, body = tr.post(f"/api/episodes/{eid}/fragments", p)
            assert code in (200, 201), f"seed submit failed {code}: {body}"

    # ---- Phase 2: sharded results vs torch full reference (original) -----
    boot0 = bootstrap_of(spec.end_payload())
    ref0 = torch_gae_reference(spec.steps and [r for r, _ in spec.steps],
                                [v for _, v in spec.steps], boot0)
    shard_adv0, shard_delta0, meta0 = collect_shard_advantages(tr, eid, spec)
    cmp_adv0 = compare_maps(shard_adv0, ref0["advantage"], f"{spec.episode_id}/initial-advantage")
    cmp_delta0 = compare_maps(shard_delta0, ref0["td_error"], f"{spec.episode_id}/initial-delta")

    # Capture an early-fragment A_0 for the correction-cascade check.
    early_start = spec.fragments[0].start
    code, q_early_before = tr.get(f"/api/episodes/{eid}/fragments/{early_start}")
    a0_before = q_early_before["steps"][0]["advantage"]

    phase_initial = {
        "stage": "shuffled+gap-filled, original data",
        "pending_observed_before_gap_fill": pending_ok,
        "end": spec.end_payload(),
        "bootstrap": boot0,
        "fragment_read_counts": meta0,
        "advantage_comparison": {k: v for k, v in cmp_adv0.items() if k != "per_step_diff"},
        "delta_max_abs_diff": cmp_delta0["max_abs_diff"],
    }
    result["phases"].append(phase_initial)

    # ---- Phase 3: same-range correction of the terminal fragment ----------
    assert spec.correction, f"{spec.episode_id} has no correction script"
    corr_payload = spec.correction["payload"]
    corr_range = [corr_payload["start_step"],
                  corr_payload["start_step"] + len(corr_payload["steps"])]
    code, body = tr.post(f"/api/episodes/{eid}/fragments", corr_payload)
    assert code == 200 and body.get("action") == "corrected", (
        f"terminal correction should be 200/corrected, got {code} {body}"
    )

    # Rebuild the FULL corrected episode arrays + bootstrap.
    corrected_steps: list[tuple[float, float]] = list(spec.steps)
    cs = corr_payload["start_step"]
    for i, st in enumerate(corr_payload["steps"]):
        corrected_steps[cs + i] = (float(st["reward"]), float(st["value"]))
    boot1 = bootstrap_of(corr_payload["end"])
    ref1 = torch_gae_reference(
        [r for r, _ in corrected_steps], [v for _, v in corrected_steps], boot1
    )
    shard_adv1, shard_delta1, meta1 = collect_shard_advantages(tr, eid, spec)
    cmp_adv1 = compare_maps(shard_adv1, ref1["advantage"],
                            f"{spec.episode_id}/corrected-advantage")
    cmp_delta1 = compare_maps(shard_delta1, ref1["td_error"],
                              f"{spec.episode_id}/corrected-delta")

    code, q_early_after = tr.get(f"/api/episodes/{eid}/fragments/{early_start}")
    assert q_early_after["status"] == "computed"
    a0_after = q_early_after["steps"][0]["advantage"]
    cascade_changed = a0_after != a0_before

    phase_corrected = {
        "stage": "terminal fragment corrected by original range",
        "change": spec.correction["change"],
        "corrected_range": corr_range,
        "end": corr_payload["end"],
        "bootstrap": boot1,
        "fragment_read_counts": meta1,
        "early_fragment_A0_before": a0_before,
        "early_fragment_A0_after": a0_after,
        "early_A0_changed_after_tail_correction": cascade_changed,
        "advantage_comparison": {k: v for k, v in cmp_adv1.items() if k != "per_step_diff"},
        "delta_max_abs_diff": cmp_delta1["max_abs_diff"],
        "per_step_diff_after": cmp_adv1["per_step_diff"],
    }
    result["phases"].append(phase_corrected)
    result["passes"] = (
        cmp_adv0["passes_tol_1e9"]
        and cmp_adv1["passes_tol_1e9"]
        and cmp_delta0["max_abs_diff"] <= TOL
        and cmp_delta1["max_abs_diff"] <= TOL
        and cascade_changed
    )
    result["max_abs_diff_overall"] = max(
        cmp_adv0["max_abs_diff"], cmp_adv1["max_abs_diff"],
        cmp_delta0["max_abs_diff"], cmp_delta1["max_abs_diff"],
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=None,
                    help="对运行中的服务打 HTTP；缺省使用进程内 TestClient")
    ap.add_argument("--json-out", default=None, help="把完整核对结果写入该 JSON 文件")
    ap.add_argument("--tag", default=None, help="运行标签（默认时间戳），用于隔离核对回合")
    args = ap.parse_args()

    print("=" * 78)
    print("分片 GAE vs CPU PyTorch float64 整回合参考  (γ=0.9, λ=0.8, tol=%.0e)" % TOL)
    print("torch:", end=" ")
    try:
        import torch
        print(torch.__version__, "| threads:", torch.get_num_threads(),
              "| dtype check:", torch.tensor(1.0, dtype=torch.float64).dtype)
    except ImportError:
        print("NOT INSTALLED")
        return 2

    if args.base_url:
        print("transport: HTTP", args.base_url)
        tr = HttpTransport(args.base_url)
        code, health = tr.get("/api/health")
        if code != 200:
            print(f"服务不可用: GET /api/health -> {code}")
            return 2
        print("health:", health.get("status"), "gamma", health.get("gamma"),
              "lambda", health.get("lambda"))
    else:
        print("transport: in-process FastAPI TestClient")
        tr = TestClientTransport()

    tag = args.tag or str(int(time.time() * 1000))
    specs = [ex.get_episode("arm-grasp-natural"), ex.get_episode("arm-grasp-truncated")]
    all_results = []
    overall_ok = True
    for spec in specs:
        print("-" * 78)
        print(f"场景: {spec.episode_id} — {spec.title}")
        try:
            res = run_scenario(tr, spec, tag)
        except Exception as e:  # noqa: BLE001
            print("  ❌ 场景异常:", repr(e))
            overall_ok = False
            all_results.append({"episode_id": spec.episode_id, "error": repr(e), "passes": False})
            continue
        all_results.append(res)
        for ph in res["phases"]:
            ac = ph["advantage_comparison"]
            print(f"  [{ph['stage']}]")
            print(f"    end={ph['end']}  bootstrap={ph['bootstrap']}")
            print(f"    advantage max|Δ| = {ac['max_abs_diff']:.3e} "
                  f"(worst step t={ac['worst_step']}, n={ac['steps']}) "
                  f"-> {'PASS <= 1e-9' if ac['passes_tol_1e9'] else 'FAIL'}")
            print(f"    td_error  max|Δ| = {ph['delta_max_abs_diff']:.3e}")
            if "early_fragment_A0_before" in ph:
                print(f"    更正末段后前段 A0: {ph['early_fragment_A0_before']:.12f} -> "
                      f"{ph['early_fragment_A0_after']:.12f} "
                      f"(cascade={ph['early_A0_changed_after_tail_correction']})")
            for m in ph["fragment_read_counts"]:
                print(f"    片 {m['range']}: 收片读 {m['ingest_read_raw_steps']} 步 / "
                      f"查片读 {m['query_read_raw_steps']} 步")
        print(f"  => 场景结论: {'PASS' if res['passes'] else 'FAIL'} "
              f"(overall max|Δ|={res['max_abs_diff_overall']:.3e})")
        overall_ok = overall_ok and res["passes"]

    print("=" * 78)
    print("总体结论:", "全部通过 ✅  分片与 PyTorch float64 参考逐步差 ≤ 1e-9"
          if overall_ok else "存在失败 ❌")

    if args.json_out:
        out_path = os.path.abspath(args.json_out)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"tol": TOL, "gamma": GAMMA, "lambda": LAMBDA,
                        "torch_version": torch.__version__,
                        "transport": args.base_url or "testclient",
                        "tag": tag, "all_pass": overall_ok,
                        "results": all_results}, fh, ensure_ascii=False, indent=2)
        print("结果已写入", out_path)

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
