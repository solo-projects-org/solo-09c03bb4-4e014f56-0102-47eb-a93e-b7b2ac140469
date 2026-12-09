#!/usr/bin/env python3
"""把 app.examples 中的确定性样例导出为 examples/*.json 供人工/ grader 使用。

生成：
  examples/natural_episode.json      自然终止样例（含乱序提交序列、缺口、更正）
  examples/truncated_episode.json    时限截断样例（含乱序序列、末段更正）
  examples/gap_demo.json             乱序补片演示（留缺口阶段 + 缺失片）
  examples/payloads/natural_*.json   每个自然样例片段的独立 POST body（按到达顺序）
  examples/payloads/truncated_*.json
  examples/payloads/gap_*.json
  examples/payloads/correction_*.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import examples as ex  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples"
PAY = OUT / "payloads"


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


def episode_bundle(spec: ex.ExampleEpisode) -> dict:
    return {
        "episode_id": spec.episode_id,
        "title": spec.title,
        "summary": spec.summary,
        "gamma": ex.GAMMA,
        "lambda": ex.LAMBDA,
        "canonical_steps": [{"index": i, "reward": r, "value": v}
                            for i, (r, v) in enumerate(spec.steps)],
        "end": spec.end_payload(),
        "fragment_partition": [
            {"start_step": f.start, "end_step": f.end_step, "label": f.label,
             "payload": f.payload()}
            for f in spec.fragments
        ],
        "arrival_order": spec.order,
        "arrival_payloads": spec.ordered_payloads(),
        "gap_stage_payloads": spec.gapped_payloads(),
        "missing_fragment": spec.missing_fragment().payload() if spec.missing_fragment() else None,
        "scripted_correction": spec.correction,
    }


def main() -> int:
    OUT.mkdir(exist_ok=True)
    PAY.mkdir(exist_ok=True)

    natural = ex.get_episode("arm-grasp-natural")
    truncated = ex.get_episode("arm-grasp-truncated")
    gap = ex.get_episode("arm-grasp-gap-demo")

    dump(OUT / "natural_episode.json", episode_bundle(natural))
    dump(OUT / "truncated_episode.json", episode_bundle(truncated))
    dump(OUT / "gap_demo.json", episode_bundle(gap))

    # Individual POST bodies in arrival order.
    for prefix, spec in (("natural", natural), ("truncated", truncated), ("gap", gap)):
        for seq, idx in enumerate(spec.order):
            p = spec.fragments[idx].payload()
            dump(PAY / f"{prefix}_{seq:02d}_start{p['start_step']}.json", p)
        if spec.gap_fragment_index is not None:
            m = spec.missing_fragment()
            assert m is not None
            dump(PAY / f"{prefix}_missing_start{m.start}.json", m.payload())
        if spec.correction:
            dump(PAY / f"{prefix}_correction.json", spec.correction["payload"])

    # A tiny hand-checkable example (2 episodes, 4 steps) for quick curl use.
    tiny_natural = {
        "episode_id": "tiny-natural",
        "fragments": [
            {"start_step": 0,
             "steps": [{"reward": 1.0, "value": 0.5},
                       {"reward": 0.0, "value": 0.5},
                       {"reward": 0.0, "value": 0.5}],
             "end": {"kind": "natural"}},
        ],
        "expected_advantages_float64": [0.6548, -0.41, -0.5],
        "note": "γ=0.9 λ=0.8 手算：A2=-0.5；A1=-0.05+0.72*(-0.5)=-0.41；A0=0.95+0.72*(-0.41)=0.6548",
    }
    dump(OUT / "tiny_handcheck.json", tiny_natural)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
