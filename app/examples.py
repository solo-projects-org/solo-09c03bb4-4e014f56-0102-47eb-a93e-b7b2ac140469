"""Deterministic example trajectories for the arm-grasping scenario.

The same canonical arrays are used by:

* the web UI "load examples" button (``POST /api/examples/load``);
* ``scripts/seed_examples.py`` (live HTTP walkthrough);
* ``scripts/export_examples.py`` (writes the JSON samples under ``examples/``);
* ``scripts/verify_gae_torch.py`` (builds the CPU PyTorch float64 reference).

Nothing here touches the network or the filesystem at import time, so the
numbers are stable and reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .gae import GAMMA, LAMBDA


@dataclass(frozen=True)
class FragmentSpec:
    start: int
    steps: tuple[tuple[float, float], ...]  # (reward, value) per step
    end: dict[str, Any] | None = None
    label: str = ""

    def payload(self) -> dict[str, Any]:
        return {
            "start_step": self.start,
            "steps": [{"reward": r, "value": v} for r, v in self.steps],
            "end": self.end,
        }

    @property
    def end_step(self) -> int:
        return self.start + len(self.steps)


@dataclass
class ExampleEpisode:
    episode_id: str
    title: str
    summary: str
    steps: list[tuple[float, float]]  # canonical full episode, global order
    fragments: list[FragmentSpec]      # natural partition order
    order: list[int]                   # fragment indices in arrival order
    gap_fragment_index: int | None = None
    correction: dict[str, Any] | None = None  # scripted same-range correction

    def end_payload(self) -> dict[str, Any] | None:
        for f in self.fragments:
            if f.end is not None:
                return f.end
        return None

    def ordered_payloads(self) -> list[dict[str, Any]]:
        return [self.fragments[i].payload() for i in self.order]

    def gapped_payloads(self) -> list[dict[str, Any]]:
        """Submissions for the out-of-order gap demo (one middle patch withheld)."""
        gi = self.gap_fragment_index
        return [
            self.fragments[i].payload()
            for i in self.order
            if gi is None or i != gi
        ]

    def missing_fragment(self) -> FragmentSpec | None:
        if self.gap_fragment_index is None:
            return None
        return self.fragments[self.gap_fragment_index]


def _jitter(seed: int, n: int, amp: float) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-amp, amp) for _ in range(n)]


# ---------------------------------------------------------------------------
# Episode 1: natural termination (grasp succeeded), bootstrap v_T = 0
# ---------------------------------------------------------------------------

def _natural_episode() -> ExampleEpisode:
    t_len = 12
    progress = [
        0.05, 0.12, 0.22, 0.34, 0.47, 0.60,
        0.72, 0.82, 0.90, 0.96, 0.99, 1.00,
    ]
    rewards = [round(0.03 + 0.06 * q, 6) for q in progress]
    # Contact / close / lift / success shaped bonuses.
    rewards[8] = 0.15
    rewards[9] = 0.20
    rewards[10] = 0.30
    rewards[11] = 1.00  # grasp success -> environment terminates naturally
    jitter = _jitter(20261208, t_len, 0.012)
    values = [round(0.22 + 1.18 * q + jitter[t], 6) for t, q in enumerate(progress)]

    steps = list(zip(rewards, values))
    end_natural = {"kind": "natural"}

    def chunk(s: int, n: int, with_end: bool = False, label: str = "") -> FragmentSpec:
        return FragmentSpec(
            start=s,
            steps=tuple(steps[s : s + n]),
            end=dict(end_natural) if with_end else None,
            label=label,
        )

    fragments = [
        chunk(0, 4, label="approach-a"),
        chunk(4, 4, label="approach-b"),
        chunk(8, 4, with_end=True, label="grasp-success-tail"),
    ]
    # Worker return order is deliberately scrambled: tail -> head -> middle.
    order = [2, 0, 1]

    # Scripted correction of the terminal fragment by its ORIGINAL range:
    # bump the final success reward (a reported measurement correction).
    corrected_steps = list(steps[8:12])
    cr = list(corrected_steps)
    cr[3] = (1.25, cr[3][1])  # r_11: 1.00 -> 1.25
    correction = {
        "fragment_index": 2,
        "payload": FragmentSpec(
            start=8, steps=tuple(cr), end={"kind": "natural"},
            label="grasp-success-tail-corrected",
        ).payload(),
        "change": "末段 [8,12) 原范围更正：成功奖励 r_11 1.00 -> 1.25（自然终止 bootstrap 仍为 0）",
    }

    return ExampleEpisode(
        episode_id="arm-grasp-natural",
        title="机械臂抓取 · 自然终止样例（成功）",
        summary=(
            "T=12 步，末步抓取成功后环境自然结束；末观测价值按规则取 0。"
            "三片按 [8,12)→[0,4)→[4,8) 乱序回传，含 [4,8) 缺口补片与末段更正。"
        ),
        steps=steps,
        fragments=fragments,
        order=order,
        gap_fragment_index=1,  # [4,8) withheld in the gap stage
        correction=correction,
    )


# ---------------------------------------------------------------------------
# Episode 2: simulation time-limit truncation, bootstrap = reported tail value
# ---------------------------------------------------------------------------

def _truncated_episode() -> ExampleEpisode:
    t_len = 10
    progress = [
        0.05, 0.14, 0.25, 0.37, 0.49, 0.60,
        0.70, 0.79, 0.87, 0.93,
    ]
    rewards = [round(0.02 + 0.05 * q, 6) for q in progress]
    rewards[8] = 0.08   # contact attempt near the limit
    rewards[9] = 0.04   # final simulation step before time limit
    jitter = _jitter(20261209, t_len, 0.010)
    values = [round(0.10 + 0.55 * q + jitter[t], 6) for t, q in enumerate(progress)]

    tail_value = 0.42  # 末段上报的末观测价值 V(s_T)
    steps = list(zip(rewards, values))
    end_trunc = {"kind": "truncated", "tail_value": tail_value}

    def chunk(s: int, n: int, with_end: bool = False, label: str = "") -> FragmentSpec:
        return FragmentSpec(
            start=s,
            steps=tuple(steps[s : s + n]),
            end=dict(end_trunc) if with_end else None,
            label=label,
        )

    fragments = [
        chunk(0, 3, label="approach-1"),
        chunk(3, 4, label="approach-2"),
        chunk(7, 3, with_end=True, label="time-limit-tail"),
    ]
    # Scrambled arrival: middle -> tail -> head.
    order = [1, 2, 0]

    # Scripted correction of the last segment by original range: the worker
    # re-reports the final observation value (0.42 -> 0.60) and fixes r_9.
    corrected_steps = list(steps[7:10])
    cr = list(corrected_steps)
    cr[2] = (0.09, cr[2][1])  # r_9: 0.04 -> 0.09
    correction = {
        "fragment_index": 2,
        "payload": FragmentSpec(
            start=7,
            steps=tuple(cr),
            end={"kind": "truncated", "tail_value": 0.60},
            label="time-limit-tail-corrected",
        ).payload(),
        "change": "末段 [7,10) 按原范围更正：截断末观测价值 tail_value 0.42 -> 0.60，r_9 0.04 -> 0.09",
    }

    return ExampleEpisode(
        episode_id="arm-grasp-truncated",
        title="机械臂抓取 · 时限截断样例",
        summary=(
            "T=10 步，仿真到达时限仍未完成抓取，按截断处理；"
            "bootstrap 取末段上报的末观测价值 tail_value=0.42。"
            "三片按 [3,7)→[7,10)→[0,3) 乱序回传，并演示末段 tail_value 更正后前段重算。"
        ),
        steps=steps,
        fragments=fragments,
        order=order,
        gap_fragment_index=None,
        correction=correction,
    )


# ---------------------------------------------------------------------------
# Episode 3: dedicated out-of-order gap-patching demo (natural ending)
# ---------------------------------------------------------------------------

def _gap_episode() -> ExampleEpisode:
    """A compact episode used by the UI one-click gap demo."""
    t_len = 8
    rewards = [0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.22, 0.90]
    values = [0.10, 0.16, 0.22, 0.28, 0.34, 0.42, 0.55, 0.80]
    steps = list(zip(rewards, values))
    fragments = [
        FragmentSpec(0, tuple(steps[0:3]), None, "head-[0,3)"),
        FragmentSpec(3, tuple(steps[3:6]), None, "middle-[3,6)"),
        FragmentSpec(6, tuple(steps[6:8]), {"kind": "natural"}, "tail-[6,8)"),
    ]
    # Tail and head arrive first; the middle patch is the gap.
    order = [2, 0, 1]
    correction = {
        "fragment_index": 2,
        "payload": FragmentSpec(
            6,
            (steps[6], (0.95, steps[7][1])),
            {"kind": "natural"},
            "tail-corrected",
        ).payload(),
        "change": "更正末段 [6,8)：r_7 0.90 -> 0.95",
    }
    return ExampleEpisode(
        episode_id="arm-grasp-gap-demo",
        title="乱序补片演示（留缺口 → 补片 → 重算）",
        summary=(
            "T=8。先到末段 [6,8)（带 natural 结束）与头段 [0,3)，"
            "查询 [0,3) 因 [3,6) 缺失而待算；一键补入 [3,6) 后立即出逐步优势。"
        ),
        steps=steps,
        fragments=fragments,
        order=order,
        gap_fragment_index=1,
        correction=correction,
    )


EPISODES: dict[str, ExampleEpisode] = {
    ep.episode_id: ep
    for ep in (_natural_episode(), _truncated_episode(), _gap_episode())
}

DATASETS: dict[str, list[str]] = {
    "both": ["arm-grasp-natural", "arm-grasp-truncated"],
    "natural": ["arm-grasp-natural"],
    "truncated": ["arm-grasp-truncated"],
    "gap": ["arm-grasp-gap-demo"],
    "all": ["arm-grasp-natural", "arm-grasp-truncated", "arm-grasp-gap-demo"],
}


def get_episode(episode_id: str) -> ExampleEpisode:
    return EPISODES[episode_id]
