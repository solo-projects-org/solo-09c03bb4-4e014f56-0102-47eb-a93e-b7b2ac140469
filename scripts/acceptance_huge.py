#!/usr/bin/env python3
"""超大有限数值（≈1e308）场景的真实 HTTP 行为验收。

对应任务要求：
  * 自然结束的两步回合，按步上报 (reward, value) = (1e308, 1e308)、(0, 1e308)；
    整段提交与拆片提交时，首步 TD 误差 / 优势 / 回报估计分别为
    9e307 / 1.8e307 / 1.18e308，相对误差 <= 1e-12；
  * 结束规则不变（natural bootstrap=0；truncated 用 tail_value）；
  * 缺少计算所需轨迹时仍为 pending（待算）；
  * 若提交使任何可算步的最终结果超出接口有限数值范围，返回 4xx 并指出
    回合与步号，拒绝本次提交；
  * 退回后网页所用的查询接口（片段查询 / advantages / episodes）仍能看到
    提交前的片段、状态和数值。

用法：
    python3 scripts/acceptance_huge.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import httpx

PASS = 0
FAIL = 0
FAILURES: list[str] = []

HUGE = 1e308
REL_TOL = 1e-12
EXP = {"td_error": 9e307, "advantage": 1.8e307, "return_estimate": 1.18e308}


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  ❌ {name} -- {detail}")


def rel_close(got: float, expected: float) -> bool:
    return isinstance(got, (int, float)) and math.isfinite(got) and (
        abs(got - expected) / abs(expected) <= REL_TOL
    )


def canonical_step0(q: dict) -> dict:
    return q["steps"][0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    tag = str(int(time.time() * 1000))
    print(f"超大数值验收目标: {base}  (run tag {tag})")

    with httpx.Client(base_url=base, timeout=30) as c:
        r = c.get("/api/health")
        check("服务健康且 γ=0.9 λ=0.8",
              r.status_code == 200 and r.json().get("gamma") == 0.9
              and r.json().get("lambda") == 0.8, r.text[:200])

        # ---- 1. 整段提交 canonical 两步自然回合 ---------------------------
        eid_whole = f"huge-whole-{tag}"
        whole_body = {
            "start_step": 0,
            "steps": [
                {"reward": HUGE, "value": HUGE},
                {"reward": 0.0, "value": HUGE},
            ],
            "end": {"kind": "natural"},
        }
        r = c.post(f"/api/episodes/{eid_whole}/fragments", json=whole_body)
        check("整段超大值提交 -> 201", r.status_code == 201,
              f"{r.status_code} {r.text[:300]}")
        check("整段提交回执 action=created 且受影响片标 computed",
              r.json().get("action") == "created"
              and all(a["status"] == "computed"
                      for a in r.json().get("affected_queries", [])),
              r.text[:300])

        r = c.get(f"/api/episodes/{eid_whole}/fragments/0")
        check("整段查片 -> 200", r.status_code == 200, f"{r.status_code} {r.text[:200]}")
        raw = r.text
        check("响应体不含 NaN/Infinity 字面量",
              "NaN" not in raw and "Infinity" not in raw, raw[:200])
        q = r.json()
        check("整段查询 status=computed（不是空优势）",
              q.get("status") == "computed" and q["steps"][0].get("advantage") is not None,
              raw[:400])
        check("natural bootstrap=0", q.get("bootstrap_value") == 0.0, str(q.get("bootstrap_value")))
        s0 = canonical_step0(q)
        for key, expected in EXP.items():
            check(f"整段首步 {key} ≈ {expected:.3e}（rel<=1e-12）",
                  rel_close(s0.get(key), expected),
                  f"got={s0.get(key)!r}")
        s1 = q["steps"][1]
        check("整段末步 δ=A=-1e308 且回报估计精确抵消为 0",
              s1["td_error"] == -HUGE and s1["advantage"] == -HUGE
              and s1["return_estimate"] == 0.0, str(s1))

        # ---- 2. 拆片提交：头片先到（待算），末片后补 ---------------------
        eid_split = f"huge-split-{tag}"
        r = c.post(f"/api/episodes/{eid_split}/fragments",
                   json={"start_step": 0, "steps": [{"reward": HUGE, "value": HUGE}]})
        check("拆片头片 [0,1) 提交 -> 201", r.status_code == 201, r.text[:200])
        r = c.get(f"/api/episodes/{eid_split}/fragments/0")
        qp = r.json()
        check("末片未到时头片 pending（结束未知）",
              r.status_code == 200 and qp["status"] == "pending"
              and qp.get("reason") == "episode_end_unknown",
              f"{r.status_code} {qp.get('status')} {qp.get('reason')}")
        check("pending 行仍回显有限原始 r/V，优势为 null",
              qp["steps"][0]["reward"] == HUGE and qp["steps"][0]["value"] == HUGE
              and qp["steps"][0]["advantage"] is None, str(qp["steps"][0]))

        r = c.post(f"/api/episodes/{eid_split}/fragments",
                   json={"start_step": 1,
                         "steps": [{"reward": 0.0, "value": HUGE}],
                         "end": {"kind": "natural"}})
        check("拆片末片 [1,2) 带 natural 提交 -> 201",
              r.status_code == 201, f"{r.status_code} {r.text[:200]}")
        r = c.get(f"/api/episodes/{eid_split}/fragments/0")
        q = r.json()
        check("补末片后头片 computed", q.get("status") == "computed", q.get("reason", ""))
        s0 = canonical_step0(q)
        for key, expected in EXP.items():
            check(f"拆片首步 {key} ≈ {expected:.3e}（rel<=1e-12）",
                  rel_close(s0.get(key), expected), f"got={s0.get(key)!r}")

        # trainer pull must carry real numbers for every fragment.
        r = c.get(f"/api/episodes/{eid_split}/advantages")
        check("GET /advantages -> 200 且两片均 computed",
              r.status_code == 200
              and [f["start_step"] for f in r.json()["fragments"]] == [0, 1]
              and all(f["status"] == "computed" for f in r.json()["fragments"]),
              r.text[:300])
        for f in r.json()["fragments"]:
            for s in f.get("steps", []):
                for key in ("td_error", "advantage", "return_estimate"):
                    if key in s:
                        check(f"advantages 片 {f['start_step']} 步 {s['index']} {key} 为有限数",
                              s[key] is not None and math.isfinite(s[key]), str(s.get(key)))

        # ---- 3. 缺轨迹 + 超大值仍 pending ---------------------------------
        eid_gap = f"huge-gap-{tag}"
        c.post(f"/api/episodes/{eid_gap}/fragments",
              json={"start_step": 0, "steps": [{"reward": HUGE, "value": HUGE}]})
        c.post(f"/api/episodes/{eid_gap}/fragments",
              json={"start_step": 3, "steps": [{"reward": 0.0, "value": HUGE}],
                    "end": {"kind": "natural"}})
        r = c.get(f"/api/episodes/{eid_gap}/fragments/0")
        q = r.json()
        check("缺 [1,3) 时头片仍 pending 并报告缺失范围",
              q["status"] == "pending"
              and q["compute"]["missing_ranges"] == [[1, 3]]
              and q["compute"]["required_raw_steps"] == 4,
              json_dumps(q)[:300])

        # ---- 4. 截断结束规则在超大值下仍生效 ------------------------------
        eid_trunc = f"huge-trunc-{tag}"
        body_t = {
            "start_step": 0,
            "steps": [{"reward": 0.0, "value": HUGE}],
            "end": {"kind": "truncated", "tail_value": HUGE},
        }
        r = c.post(f"/api/episodes/{eid_trunc}/fragments", json=body_t)
        check("超大 truncated 末段提交 -> 201", r.status_code == 201, r.text[:200])
        q = c.get(f"/api/episodes/{eid_trunc}/fragments/0").json()
        s0 = q["steps"][0]
        check("truncated bootstrap=tail_value=1e308",
              q.get("bootstrap_value") == HUGE, str(q.get("bootstrap_value")))
        check("truncated 首步 δ=A≈-1e307、R≈9e307",
              rel_close(s0["td_error"], -1e307) and rel_close(s0["advantage"], -1e307)
              and rel_close(s0["return_estimate"], 9e307), str(s0))

        # ---- 5. 真正越界的提交被拒绝，且旧状态完整可见 --------------------
        eid_rej = f"huge-reject-{tag}"
        c.post(f"/api/episodes/{eid_rej}/fragments",
               json={"start_step": 0, "steps": [{"reward": 0.1, "value": 0.2}]})
        c.post(f"/api/episodes/{eid_rej}/fragments",
               json={"start_step": 1,
                     "steps": [{"reward": 0.0, "value": HUGE}],
                     "end": {"kind": "natural"}})
        before = c.get(f"/api/episodes/{eid_rej}/fragments/0").json()
        before_adv = before["steps"][0]["advantage"]
        before_rev = before["fragment"]["revision"]

        overflow_body = {"start_step": 0,
                         "steps": [{"reward": HUGE, "value": 0.0}]}
        r = c.post(f"/api/episodes/{eid_rej}/fragments", json=overflow_body)
        check("越界更正提交 -> 409 result_out_of_range",
              r.status_code == 409
              and r.json().get("detail", {}).get("code") == "result_out_of_range",
              f"{r.status_code} {r.text[:300]}")
        detail = r.json().get("detail", {}) if r.status_code == 409 else {}
        check("错误体指出回合 id", detail.get("episode_id") == eid_rej, str(detail)[:300])
        check("错误体指出步号（含全局步 0）",
              isinstance(detail.get("step_numbers"), list) and 0 in detail["step_numbers"],
              str(detail.get("step_numbers")))
        check("错误体含 out_of_range_steps 明细且 JSON 安全（value=null,value_text）",
              isinstance(detail.get("out_of_range_steps"), list)
              and detail["out_of_range_steps"]
              and all(v.get("index") == 0 and v.get("value") is None
                      and "inf" in str(v.get("value_text"))
                      for v in detail["out_of_range_steps"]),
              str(detail.get("out_of_range_steps"))[:300])
        check("中文消息同时包含回合与步号",
              eid_rej in detail.get("message", "") and "0" in detail.get("message", ""),
              detail.get("message", ""))

        # Existing query API still serves the pre-submission fragment/values.
        r = c.get(f"/api/episodes/{eid_rej}/fragments/0")
        q = r.json()
        check("退回后查片仍 200 computed 且修订号不变",
              r.status_code == 200 and q["status"] == "computed"
              and q["fragment"]["revision"] == before_rev == 1,
              f"{r.status_code} rev={q.get('fragment', {}).get('revision')}")
        check("退回后原始数值未变（r0=0.1）",
              q["steps"][0]["reward"] == 0.1 and q["steps"][0]["value"] == 0.2,
              str(q["steps"][0]))
        check("退回后优势逐值不变",
              q["steps"][0]["advantage"] == before_adv,
              f"before={before_adv!r} after={q['steps'][0]['advantage']!r}")

        r = c.get(f"/api/episodes/{eid_rej}/advantages")
        adv = r.json()
        f0 = next(f for f in adv["fragments"] if f["start_step"] == 0)
        check("退回后 /advantages 头片仍 computed 且数值为提交前",
              r.status_code == 200 and f0["status"] == "computed"
              and f0["steps"][0]["reward"] == 0.1
              and f0["steps"][0]["advantage"] == before_adv,
              r.text[:300])

        r = c.get(f"/api/episodes/{eid_rej}")
        ep = r.json()
        check("退回后回合详情仍只有原两片 [0,1)/[1,2)",
              sorted(f["start_step"] for f in ep["fragments"]) == [0, 1]
              and [f["revision"] for f in ep["fragments"]] == [1, 1],
              str([(f["start_step"], f["revision"]) for f in ep["fragments"]]))

        # ---- 6. 越界补片同样被拒，缺口保持 pending ------------------------
        eid_gaprej = f"huge-gaprej-{tag}"
        c.post(f"/api/episodes/{eid_gaprej}/fragments",
               json={"start_step": 0, "steps": [{"reward": HUGE, "value": HUGE}]})
        c.post(f"/api/episodes/{eid_gaprej}/fragments",
               json={"start_step": 3, "steps": [{"reward": 0.0, "value": HUGE}],
                     "end": {"kind": "natural"}})
        r = c.post(f"/api/episodes/{eid_gaprej}/fragments",
                   json={"start_step": 1,
                         "steps": [{"reward": HUGE, "value": 0.0},
                                   {"reward": HUGE, "value": 0.0}]})
        check("越界补片 -> 409 result_out_of_range",
              r.status_code == 409
              and r.json()["detail"]["code"] == "result_out_of_range",
              f"{r.status_code} {r.text[:200]}")
        q = c.get(f"/api/episodes/{eid_gaprej}/fragments/0").json()
        check("越界补片退回后缺口仍为 [[1,3)] 且头片 pending",
              q["status"] == "pending" and q["compute"]["missing_ranges"] == [[1, 3]],
              str(q.get("compute", {}).get("missing_ranges")))

    print("=" * 70)
    print(f"超大数值验收结果：PASS={PASS}  FAIL={FAIL}")
    if FAILURES:
        print("失败项：")
        for f in FAILURES:
            print(" -", f)
        return 1
    print("全部超大数值行为验收通过 ✅")
    return 0


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except httpx.ConnectError as e:
        print(f"无法连接服务：{e}\n请先启动：docker compose up --build 或 "
              f"PERSIST_PATH=... python3 -m uvicorn app.main:app --port 8000")
        raise SystemExit(2)
