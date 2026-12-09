"""Pydantic request/response schemas for the fragment service."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .gae import GAMMA, LAMBDA


class EndInfo(BaseModel):
    """Episode-ending information carried by the terminal fragment.

    ``natural``   -> the environment terminated on its own; the final
                    observation value (bootstrap v_T) is fixed to 0.
    ``truncated`` -> the simulation hit the time limit; ``tail_value`` is the
                    value estimate the last segment reported for that final
                    observation and is used as v_T.
    """

    kind: Literal["natural", "truncated"]
    tail_value: float | None = Field(
        default=None,
        description="末观测价值 V(s_T); required and used only for truncated.",
    )

    @model_validator(mode="after")
    def _check_tail(self) -> "EndInfo":
        if self.kind == "truncated":
            if self.tail_value is None:
                raise ValueError(
                    "end.kind='truncated' requires end.tail_value "
                    "(末段上报的末观测价值)"
                )
            if not math.isfinite(self.tail_value):
                raise ValueError("end.tail_value must be a finite number")
        else:
            # Natural termination always bootstraps from 0; any supplied
            # tail_value is irrelevant and normalised away.
            object.__setattr__(self, "tail_value", None)
        return self

    def bootstrap_value(self) -> float:
        if self.kind == "natural":
            return 0.0
        assert self.tail_value is not None
        return float(self.tail_value)


class StepIn(BaseModel):
    """One raw trajectory step: reward r_t and value estimate V(s_t)."""

    reward: float = Field(description="该步奖励 r_t")
    value: float = Field(description="该步观测的价值估计 V(s_t)")

    @model_validator(mode="after")
    def _finite(self) -> "StepIn":
        for name in ("reward", "value"):
            x = getattr(self, name)
            if not math.isfinite(x):
                raise ValueError(f"step.{name} must be a finite number")
        return self


class FragmentIn(BaseModel):
    """A worker-reported contiguous fragment.

    The fragment covers global steps ``[start_step, start_step + len(steps))``
    inside ``episode_id`` (the episode id is taken from the URL path).  The
    steps must be ordered by increasing global step.
    """

    start_step: int = Field(ge=0, description="片段起始全局步号（含）")
    steps: list[StepIn] = Field(min_length=1, description="按步序排列的逐步记录")
    end: EndInfo | None = Field(
        default=None,
        description="仅末段携带：回合结束方式与（截断时的）末观测价值",
    )


class CorrectFragmentIn(FragmentIn):
    """Explicit correction via PUT: the original range must be preserved."""

    expected_step_count: int | None = Field(
        default=None,
        description="可选；若给出则必须等于原片段步数（按原范围更正）",
    )


class HealthOut(BaseModel):
    status: str
    service: str
    gamma: float
    lambda_: float = Field(alias="lambda")
    version: str

    model_config = {"populate_by_name": True}


class ErrorDetail(BaseModel):
    code: str
    message: str
    episode_id: str | None = None
    incoming_range: list[int] | None = None
    existing_range: list[int] | None = None
    offending_ranges: list[list[int]] | None = None


class ErrorBody(BaseModel):
    detail: ErrorDetail
