#!/usr/bin/env python3
"""乱序补片 + 两种结束的现场演示脚本（对运行中的服务打真实 HTTP）。

流程（全部走与网页相同的 API）：
  1. 载入「自然终止」与「时限截断」两个完整样例 —— 片段按乱序顺序提交；
  2. 逐片查片，打印状态、bootstrap、收片/查片读取步数与 A0；
  3. 载入「乱序补片」样例的留缺口状态 -> 头段待算 -> 一键补缺失片 -> 头段出结果；
  4. 对两个样例分别执行「按原范围更正末段」，打印前段 A0 更正前后变化。

用法：python3 scripts/seed_examples.py [--base-url http://127.0.0.1:8000]
"""

from __future__ import annotations

import argparse
import sys

import httpx


def line(c="-", n=78):
    print(c * n)


def show_fragment_query(c: httpx.Client, eid: str, start: int) -> dict:
    r = c.get(f"/api/episodes/{eid}/fragments/{start}")
    q = r.json()
    if q["status"] == "computed":
        s0 = q["steps"][0]
        print(f"    片 [{q['fragment']['range'][0]},{q['fragment']['range'][1]}) "
              f"status=computed boot={q['bootstrap_value']!r} "
              f"收片读={q['ingest']['read_raw_steps']} 查片读={q['compute']['read_raw_steps']} "
              f"A_t0={s0['advantage']:.10f}")
    else:
        print(f"    片 [{q['fragment']['range'][0]},{q['fragment']['range'][1]}) "
              f"status=PENDING reason={q.get('reason')} "
              f"missing={q['compute'].get('missing_ranges')} "
              f"连续读={q['compute']['read_raw_steps']}/{q['compute'].get('required_raw_steps')}")
    return q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(base_url=base, timeout=30) as c:
        try:
            h = c.get("/api/health").raise_for_status().json()
        except Exception as e:  # noqa: BLE001
            print(f"服务不可用 {base}: {e}\n请先启动：docker compose up --build")
            return 2
        print(f"服务健康：{h['status']}  γ={h['gamma']}  λ={h['lambda']}  "
              f"decay={h['gae_decay']!r}")

        line("=")
        print("步骤 1：载入两种结束样例（提交顺序已打乱）")
        r = c.post("/api/examples/load?dataset=both").raise_for_status()
        for ep in r.json()["loaded"]:
            print(f"  回合 {ep['episode_id']}：{ep['title']}")
            for s in ep["submissions"]:
                print(f"    提交 start={s['start_step']:<3} -> {s['action']:<9} "
                      f"本片状态={s['statuses']}")

        line("-")
        print("步骤 2：逐片查片（自然终止：bootstrap 必须为 0）")
        for start in (8, 0, 4):  # tail -> head -> middle，刻意乱序查询
            show_fragment_query(c, "arm-grasp-natural", start)

        line("-")
        print("步骤 3：逐片查片（时限截断：bootstrap = 末段 tail_value=0.42）")
        for start in (7, 3, 0):
            show_fragment_query(c, "arm-grasp-truncated", start)

        line("=")
        print("步骤 4：乱序补片演示（先留缺口）")
        r = c.post("/api/examples/load?dataset=gap").raise_for_status().json()
        gap = r.get("gap") or {}
        miss = gap.get("missing_fragment") or {}
        mr = gap.get("missing_range") or [miss.get("start_step"),
                                          miss.get("start_step", 0) + len(miss.get("steps", []))]
        print(f"  缺口片段：范围 [{mr[0]},{mr[1]})，{len(miss.get('steps', []))} 步")
        q_head = show_fragment_query(c, "arm-grasp-gap-demo", 0)
        assert q_head["status"] == "pending", "补片前头段应为 pending"

        print("  >> 模拟缺失工作进程回传缺口片 …")
        r = c.post("/api/episodes/arm-grasp-gap-demo/fragments", json=miss)
        print(f"     POST -> HTTP {r.status_code} action={r.json().get('action')}")
        q_head = show_fragment_query(c, "arm-grasp-gap-demo", 0)
        assert q_head["status"] == "computed", "补片后头段应 computed"

        line("=")
        print("步骤 5：按原范围更正末段，观察前段查询按新数据重算")
        for eid in ("arm-grasp-natural", "arm-grasp-truncated"):
            before = c.get(f"/api/episodes/{eid}/fragments/0").json()
            a0_before = before["steps"][0]["advantage"]
            rb = c.post(f"/api/examples/apply-correction/{eid}").raise_for_status().json()
            after = c.get(f"/api/episodes/{eid}/fragments/0").json()
            a0_after = after["steps"][0]["advantage"]
            print(f"  {eid}")
            print(f"    更正内容：{rb['change']}")
            print(f"    前段 [0,*) A_t0：{a0_before:.12f} -> {a0_after:.12f} "
                  f"（变化 {a0_after - a0_before:+.3e}）；新 bootstrap={after['bootstrap_value']}")

        line("=")
        st = c.get("/api/stats").json()
        print("服务端累计计数：")
        for k in ("submissions_accepted", "corrections_accepted", "submissions_rejected",
                  "raw_steps_ingested_total", "queries_total", "queries_computed",
                  "queries_pending", "raw_steps_read_by_queries_total"):
            print(f"    {k} = {st.get(k)}")
        line("=")
        print("演示完成。数值严格核对请运行：")
        print("  python3 scripts/verify_gae_torch.py --base-url " + base)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except httpx.HTTPStatusError as e:
        print(f"HTTP 错误 {e.response.status_code}: {e.response.text[:500]}")
        sys.exit(1)
    except httpx.HTTPError as e:
        print(f"请求失败：{e}\n请确认服务已启动：docker compose up --build")
        sys.exit(2)
