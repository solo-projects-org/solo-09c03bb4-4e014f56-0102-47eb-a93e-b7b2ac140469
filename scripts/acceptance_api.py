#!/usr/bin/env python3
"""对运行中的收片/查片服务做行为验收（真实 HTTP）。

覆盖：
  * health/config/stats 与首页静态资源；
  * 乱序提交、缺口待算(pending)、补齐后出结果；
  * 交叠 -> 409 overlap；越过末步 -> 409 beyond_end；退回后原轨迹/结果不变；
  * 相同原范围 POST 重报 = 更正(200 corrected)；PUT 强制原范围，范围不符 409；
  * 更正末段后前段查询按新数据变化；
  * natural bootstrap=0 与 truncated bootstrap=tail_value；
  * 收片/查片读取步数字段与累计计数。

用法：python3 scripts/acceptance_api.py [--base-url http://127.0.0.1:8000]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import httpx

PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  ❌ {name} -- {detail}")


def gae_independent(rewards, values, boot, gamma=0.9, lam=0.8):
    """Independent plain-float recurrence used only as a sanity oracle."""
    t = len(rewards)
    adv = [0.0] * t
    adv_next = 0.0
    v_next = boot
    for k in range(t - 1, -1, -1):
        delta = rewards[k] + gamma * v_next - values[k]
        a = delta + gamma * lam * adv_next
        adv[k] = a
        adv_next = a
        v_next = values[k]
    return adv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    tag = str(int(time.time() * 1000))
    print(f"验收目标: {base}  (run tag {tag})")

    with httpx.Client(base_url=base, timeout=20) as c:
        # ---- 0. health / ui ------------------------------------------------
        r = c.get("/api/health")
        check("GET /api/health 200", r.status_code == 200, r.text[:200])
        h = r.json()
        check("固定 γ=0.9 λ=0.8", h.get("gamma") == 0.9 and h.get("lambda") == 0.8, str(h))

        r = c.get("/")
        check("GET / 返回网页 200 且含关键文案",
              r.status_code == 200 and "分片 GAE" in r.text and "收片" in r.text
              and "查片" in r.text and "/static/app.js" in r.text,
              f"status={r.status_code}")
        r = c.get("/static/app.js")
        check("静态 app.js 可访问", r.status_code == 200 and "fragment-form" in r.text)
        r = c.get("/openapi.json")
        paths = set(r.json().get("paths", {})) if r.status_code == 200 else set()
        for p in ["/api/episodes/{episode_id}/fragments",
                  "/api/episodes/{episode_id}/fragments/{start_step}",
                  "/api/examples/load"]:
            check(f"OpenAPI 含路由 {p}", p in paths, str(sorted(paths))[:300])

        # ---- 1. out-of-order + gap + pending -------------------------------
        eid = f"accept-gap-{tag}"
        # tail [4,6) natural arrives first (out of order)
        tail = {"start_step": 4,
                "steps": [{"reward": 0.20, "value": 0.60},
                          {"reward": 1.00, "value": 1.20}],
                "end": {"kind": "natural"}}
        r = c.post(f"/api/episodes/{eid}/fragments", json=tail)
        check("末段先到 -> 201", r.status_code == 201, f"{r.status_code} {r.text[:200]}")
        check("首片提交 action=created", r.json().get("action") == "created", r.text[:200])

        r = c.get(f"/api/episodes/{eid}/fragments/4")
        q = r.json()
        check("末段自查 computed（后缀 [4,6) 完整）",
              r.status_code == 200 and q["status"] == "computed", json.dumps(q)[:300])
        check("natural bootstrap=0", q.get("bootstrap_value") == 0.0, str(q.get("bootstrap_value")))
        check("末段收片读取步数=2", q["ingest"]["read_raw_steps"] == 2, str(q["ingest"]))
        check("末段查片读取步数=2（窗口 [4,6)）",
              q["compute"]["read_raw_steps"] == 2 and q["compute"]["window_range"] == [4, 6],
              str(q["compute"]))
        ref_tail = gae_independent([0.20, 1.00], [0.60, 1.20], 0.0)
        got_tail = [s["advantage"] for s in q["steps"]]
        check("末段优势与独立递推一致 (<1e-12)",
              max(abs(a - b) for a, b in zip(got_tail, ref_tail)) < 1e-12,
              f"{got_tail} vs {ref_tail}")

        # head [0,2) arrives; middle [2,4) missing -> pending
        head = {"start_step": 0,
                "steps": [{"reward": 0.05, "value": 0.10},
                          {"reward": 0.08, "value": 0.18}]}
        r = c.post(f"/api/episodes/{eid}/fragments", json=head)
        check("头段提交 -> 201", r.status_code == 201, r.text[:200])
        r = c.get(f"/api/episodes/{eid}/fragments/0")
        q = r.json()
        check("缺口未补时头段 pending", q["status"] == "pending", q.get("reason", ""))
        check("pending 报告缺失 [[2,4)]",
              q["compute"].get("missing_ranges") == [[2, 4]], str(q["compute"].get("missing_ranges")))
        check("pending 所需步数=6、连续可用=2",
              q["compute"].get("required_raw_steps") == 6 and q["compute"]["read_raw_steps"] == 2,
              str(q["compute"]))

        # query nonexistent fragment -> 404
        r = c.get(f"/api/episodes/{eid}/fragments/99")
        check("查询不存在片段 -> 404 fragment_not_found",
              r.status_code == 404 and r.json()["detail"]["code"] == "fragment_not_found",
              f"{r.status_code} {r.text[:150]}")

        # fill middle [2,4)
        mid = {"start_step": 2,
               "steps": [{"reward": 0.10, "value": 0.28},
                         {"reward": 0.15, "value": 0.42}]}
        r = c.post(f"/api/episodes/{eid}/fragments", json=mid)
        check("补缺口片 -> 201", r.status_code == 201, r.text[:200])
        r = c.get(f"/api/episodes/{eid}/fragments/0")
        q = r.json()
        check("补齐后头段 computed", q["status"] == "computed", q.get("reason", ""))
        check("头段查片读取步数=6（整个后缀 [0,6)）",
              q["compute"]["read_raw_steps"] == 6 and q["compute"]["window_range"] == [0, 6],
              str(q["compute"]))
        check("头段收片读取步数=2", q["ingest"]["read_raw_steps"] == 2, str(q["ingest"]))
        all_r = [0.05, 0.08, 0.10, 0.15, 0.20, 1.00]
        all_v = [0.10, 0.18, 0.28, 0.42, 0.60, 1.20]
        ref_all = gae_independent(all_r, all_v, 0.0)
        got_all = {s["index"]: s["advantage"] for s in q["steps"]}
        # q is fragment [0,2) only; fetch the other slices too
        for st in (2, 4):
            qq = c.get(f"/api/episodes/{eid}/fragments/{st}").json()
            for s in qq["steps"]:
                got_all[s["index"]] = s["advantage"]
        maxd = max(abs(got_all[i] - ref_all[i]) for i in range(6))
        check("三片拼接的逐步优势与独立 float64 递推一致 (<1e-12)", maxd < 1e-12, f"maxd={maxd}")

        # ---- 2. overlap / beyond-end rejection + preservation --------------
        before = c.get(f"/api/episodes/{eid}/fragments/0").json()
        before_adv = [s["advantage"] for s in before["steps"]]
        before_ep = c.get(f"/api/episodes/{eid}").json()
        before_ranges = sorted(tuple(x) for x in before_ep["coverage_ranges"])

        r = c.post(f"/api/episodes/{eid}/fragments",
                   json={"start_step": 1, "steps": [{"reward": 1, "value": 1},
                                                    {"reward": 1, "value": 1}]})
        check("交叠上报 [1,3) -> 409 overlap",
              r.status_code == 409 and r.json()["detail"]["code"] == "overlap",
              f"{r.status_code} {r.text[:200]}")

        r = c.post(f"/api/episodes/{eid}/fragments",
                   json={"start_step": 0, "steps": [{"reward": 1, "value": 1}] * 3})
        check("同起始步不同长度 -> 409 overlap",
              r.status_code == 409 and r.json()["detail"]["code"] == "overlap",
              f"{r.status_code} {r.text[:200]}")

        r = c.post(f"/api/episodes/{eid}/fragments",
                   json={"start_step": 6, "steps": [{"reward": 1, "value": 1}]})
        check("越过末步 [6,7) -> 409 beyond_end",
              r.status_code == 409 and r.json()["detail"]["code"] == "beyond_end",
              f"{r.status_code} {r.text[:200]}")

        r = c.post(f"/api/episodes/{eid}/fragments",
                   json={"start_step": 5, "steps": [{"reward": 1, "value": 1},
                                                    {"reward": 1, "value": 1}]})
        check("跨末步且交叠 [5,7) -> 409（overlap/beyond 均可，关键是拒绝）",
              r.status_code == 409 and r.json()["detail"]["code"] in ("overlap", "beyond_end"),
              f"{r.status_code} {r.text[:200]}")

        after_ep = c.get(f"/api/episodes/{eid}").json()
        after_ranges = sorted(tuple(x) for x in after_ep["coverage_ranges"])
        check("退回后原轨迹范围不变", after_ranges == before_ranges,
              f"before={before_ranges} after={after_ranges}")
        after = c.get(f"/api/episodes/{eid}/fragments/0").json()
        after_adv = [s["advantage"] for s in after["steps"]]
        check("退回后原查询结果不变", after_adv == before_adv, "advantage changed after rejection")
        check("退回计数 stats.submissions_rejected 增长",
              c.get("/api/stats").json()["submissions_rejected"] >= 4)

        # ---- 3. correction by original range cascades ----------------------
        new_head = {"start_step": 0,
                     "steps": [{"reward": 0.99, "value": 0.10},
                               {"reward": 0.08, "value": 0.18}]}
        r = c.post(f"/api/episodes/{eid}/fragments", json=new_head)
        check("同原范围 POST 更正头段 -> 200 corrected",
              r.status_code == 200 and r.json().get("action") == "corrected"
              and r.json()["fragment"]["revision"] == 2,
              f"{r.status_code} {r.text[:200]}")

        # tail correction via PUT (strict original range), change r_5
        corrected_tail = {"start_step": 4,
                          "expected_step_count": 2,
                          "steps": [{"reward": 0.20, "value": 0.60},
                                    {"reward": 1.50, "value": 1.20}],
                          "end": {"kind": "natural"}}
        r = c.put(f"/api/episodes/{eid}/fragments/4", json=corrected_tail)
        check("PUT 按原范围更正末段 -> 200 corrected",
              r.status_code == 200 and r.json().get("action") == "corrected",
              f"{r.status_code} {r.text[:200]}")
        q0_after_tail = c.get(f"/api/episodes/{eid}/fragments/0").json()
        a0_new = q0_after_tail["steps"][0]["advantage"]
        check("更正末段后前段查询按新数据出结果（A0 变化）",
              a0_new != before_adv[0], f"before={before_adv[0]} after={a0_new}")
        ref_corr = gae_independent([0.99, 0.08, 0.10, 0.15, 0.20, 1.50],
                                   [0.10, 0.18, 0.28, 0.42, 0.60, 1.20], 0.0)
        check("更正后前段 A0 与独立递推一致", abs(a0_new - ref_corr[0]) < 1e-12,
              f"api={a0_new} ref={ref_corr[0]}")

        r = c.put(f"/api/episodes/{eid}/fragments/4",
                  json={"start_step": 4, "steps": [{"reward": 0.1, "value": 0.2}]})
        check("PUT 步数与原范围不符 -> 409 range_mismatch",
              r.status_code == 409 and r.json()["detail"]["code"] == "range_mismatch",
              f"{r.status_code} {r.text[:160]}")
        r = c.put(f"/api/episodes/{eid}/fragments/9",
                  json={"start_step": 9, "steps": [{"reward": 0.1, "value": 0.2}]})
        check("PUT 不存在的片段 -> 404", r.status_code == 404, f"{r.status_code}")
        # Raw bodies with NaN/Infinity tokens (httpx's json= refuses them);
        # the server must reject non-finite step values with 422.
        for bad_token, label in (("NaN", "NaN 奖励"), ("Infinity", "Inf 奖励")):
            r = c.post(
                f"/api/episodes/{eid}/fragments",
                content=(
                    f'{{"start_step":3,"steps":[{{"reward": {bad_token}, "value": 0.2}}]}}'
                ),
                headers={"Content-Type": "application/json"},
            )
            check(f"{label} -> 422（有限数校验）", r.status_code == 422,
                  f"{r.status_code} {r.text[:120]}")

        # ---- 4. truncated ending bootstrap = reported tail value ------------
        teid = f"accept-trunc-{tag}"
        t1 = {"start_step": 0,
              "steps": [{"reward": 0.10, "value": 0.30},
                        {"reward": 0.12, "value": 0.40}]}
        t2 = {"start_step": 2,
              "steps": [{"reward": 0.11, "value": 0.45},
                        {"reward": 0.05, "value": 0.50}],
              "end": {"kind": "truncated", "tail_value": 0.37}}
        c.post(f"/api/episodes/{teid}/fragments", json=t1)
        r = c.post(f"/api/episodes/{teid}/fragments", json=t2)
        check("截断末段提交 -> 201", r.status_code == 201, r.text[:200])
        q = c.get(f"/api/episodes/{teid}/fragments/0").json()
        check("截断回合 computed 且 bootstrap=tail_value=0.37",
              q["status"] == "computed" and abs(q["bootstrap_value"] - 0.37) < 1e-15,
              str(q.get("bootstrap_value")))
        ref_t = gae_independent([0.10, 0.12, 0.11, 0.05], [0.30, 0.40, 0.45, 0.50], 0.37)
        got_t = {s["index"]: s["advantage"] for s in q["steps"]}
        q2 = c.get(f"/api/episodes/{teid}/fragments/2").json()
        for s in q2["steps"]:
            got_t[s["index"]] = s["advantage"]
        maxd = max(abs(got_t[i] - ref_t[i]) for i in range(4))
        check("截断 GAE 与独立递推一致 (<1e-12)", maxd < 1e-12, f"maxd={maxd}")

        # correct tail_value 0.37 -> 0.61 via same-range POST
        t2c = dict(t2)
        t2c["end"] = {"kind": "truncated", "tail_value": 0.61}
        r = c.post(f"/api/episodes/{teid}/fragments", json=t2c)
        check("截断末段 tail_value 同范围更正 -> 200",
              r.status_code == 200 and r.json()["action"] == "corrected", r.text[:160])
        q = c.get(f"/api/episodes/{teid}/fragments/0").json()
        check("更正后 bootstrap=0.61 且前段重算",
              abs(q["bootstrap_value"] - 0.61) < 1e-15 and q["status"] == "computed",
              str(q.get("bootstrap_value")))
        ref_t2 = gae_independent([0.10, 0.12, 0.11, 0.05], [0.30, 0.40, 0.45, 0.50], 0.61)
        check("更正 tail 后 A0 跟随新 bootstrap",
              abs(q["steps"][0]["advantage"] - ref_t2[0]) < 1e-12,
              f"{q['steps'][0]['advantage']} vs {ref_t2[0]}")

        # truncated without tail_value -> 422
        r = c.post(f"/api/episodes/{teid}-bad/fragments",
                  json={"start_step": 0, "steps": [{"reward": 0.1, "value": 0.2}],
                        "end": {"kind": "truncated"}})
        check("truncated 缺 tail_value -> 422", r.status_code == 422, f"{r.status_code}")

        # ---- 5. advantages trainer pull + episodes list + stats ------------
        r = c.get(f"/api/episodes/{eid}/advantages")
        adv = r.json()
        check("GET /advantages 返回 3 片且均 computed",
              r.status_code == 200 and len(adv["fragments"]) == 3
              and all(f["status"] == "computed" for f in adv["fragments"]),
              json.dumps(adv, ensure_ascii=False)[:300])
        r = c.get("/api/episodes")
        ids = [e["episode_id"] for e in r.json()["episodes"]]
        check("GET /api/episodes 含本次两个回合", eid in ids and teid in ids, str(ids[-5:]))
        st = c.get("/api/stats").json()
        for key in ("queries_total", "queries_computed", "queries_pending",
                    "raw_steps_ingested_total", "raw_steps_read_by_queries_total"):
            check(f"stats 含 {key} 且为非负整数", isinstance(st.get(key), int) and st[key] >= 0, str(st.get(key)))

    print("=" * 70)
    print(f"验收结果：PASS={PASS}  FAIL={FAIL}")
    if FAILURES:
        print("失败项：")
        for f in FAILURES:
            print(" -", f)
        return 1
    print("全部行为验收通过 ✅")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except httpx.ConnectError as e:
        print(f"无法连接服务：{e}\n请先启动：docker compose up --build 或 python3 -m uvicorn app.main:app --port 8000")
        raise SystemExit(2)
