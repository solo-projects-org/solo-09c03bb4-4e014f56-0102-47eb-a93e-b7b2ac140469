"""FastAPI app: 收片 (fragment ingestion/correction) + 查片 (GAE query).

Run locally:
    python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
or via Docker Compose (see docker-compose.yml).

The interactive dashboard is the static single-page app in ``app/static``
served at ``/``; OpenAPI docs are at ``/docs``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, examples
from .gae import GAMMA, LAMBDA
from .models import CorrectFragmentIn, FragmentIn
from .store import ConflictError, NotFoundError, Store, StoreError

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

PERSIST_PATH = os.environ.get("PERSIST_PATH", "").strip() or None

store = Store(persist_path=PERSIST_PATH)

app = FastAPI(
    title="机械臂轨迹分片 GAE 收片/查片服务",
    description=(
        "按回合(episode)与起始步(start_step)收集工作进程回传的乱序轨迹片段；"
        "固定 GAE γ=0.9、λ=0.8。自然终止 bootstrap=0，时限截断用末段上报的"
        "末观测价值。未连续接齐回合末步的片段只报 pending(待算)；交叠/越过"
        "末步的上报返回 409 且保留原轨迹。同范围重报即按原范围更正，前段查询"
        "按新数据重算。"
    ),
    version=__version__,
)


# ---------------------------------------------------------------------------
# Error mapping: domain errors -> 404 / 409 with a structured detail body
# ---------------------------------------------------------------------------


@app.exception_handler(NotFoundError)
async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": _error_body(exc)})


@app.exception_handler(ConflictError)
async def conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": _error_body(exc)})


@app.exception_handler(StoreError)
async def store_error_handler(request: Request, exc: StoreError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": _error_body(exc)})


def _sanitize_json(value: Any) -> Any:
    """Make Pydantic error payloads JSON-safe (NaN/Inf would break the strict
    JSON renderer used by Starlette's default 422 handler)."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    # FastAPI's default handler echoes exc.errors() including the raw input;
    # a NaN step value would make json.dumps(allow_nan=False) raise and turn
    # the intended 422 into a 500. Sanitise before rendering.
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_json(exc.errors())},
    )


def _error_body(exc: StoreError) -> dict[str, Any]:
    body: dict[str, Any] = {"code": exc.code, "message": exc.message}
    body.update(exc.extra)
    return body


# ---------------------------------------------------------------------------
# Meta / health / stats
# ---------------------------------------------------------------------------


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "gae-shard-service",
        "version": __version__,
        "gamma": GAMMA,
        "lambda": LAMBDA,
        "gae_decay": GAMMA * LAMBDA,
        "end_rules": {
            "natural": "末观测价值(bootstrap v_T)固定为 0",
            "truncated": "bootstrap v_T 取末段 end.tail_value",
        },
        "persist_path": PERSIST_PATH,
    }


@app.get("/api/config", tags=["meta"])
def config() -> dict[str, Any]:
    return {
        "gamma": GAMMA,
        "lambda": LAMBDA,
        "step_fields": ["reward", "value"],
        "fragment_identity": ["episode_id (path)", "start_step", "step_count/range"],
        "pending_rule": "片段 [a,b) 的 GAE 依赖连续后缀 [a,T)+bootstrap；未接齐则 pending",
        "rejection_rules": {
            "overlap": "与不同已存范围交叠 -> 409 overlap，状态不变",
            "beyond_end": "范围越过已知 T -> 409 beyond_end，状态不变",
            "correction": "相同 (start, step_count) 重报 = 按原范围更正",
        },
    }


@app.get("/api/stats", tags=["meta"])
def stats() -> dict[str, Any]:
    return store.stats_dict()


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------


@app.get("/api/episodes", tags=["episodes"])
def list_episodes() -> dict[str, Any]:
    return {"episodes": store.list_episodes()}


@app.get("/api/episodes/{episode_id}", tags=["episodes"])
def get_episode(episode_id: str) -> dict[str, Any]:
    return store.get_episode_dict(episode_id)


@app.get("/api/episodes/{episode_id}/advantages", tags=["query"])
def episode_advantages(episode_id: str) -> dict[str, Any]:
    """Trainer pull: every fragment's per-step advantages or pending marker."""
    return store.episode_advantages(episode_id)


# ---------------------------------------------------------------------------
# Fragment ingestion / correction / query
# ---------------------------------------------------------------------------


@app.post(
    "/api/episodes/{episode_id}/fragments",
    tags=["fragments"],
    summary="收片：提交片段；相同原范围重报即更正",
)
def submit_fragment(episode_id: str, payload: FragmentIn) -> JSONResponse:
    result = store.submit(episode_id, payload, explicit_correct=False)
    # New range -> 201 Created; exact-range correction -> 200 OK.
    status = 201 if result["action"] == "created" else 200
    return JSONResponse(status_code=status, content=result)


@app.put(
    "/api/episodes/{episode_id}/fragments/{start_step}",
    tags=["fragments"],
    summary="按原范围更正片段（起始步与步数必须与原片段一致）",
)
def correct_fragment(
    episode_id: str, start_step: int, payload: CorrectFragmentIn
) -> dict[str, Any]:
    if payload.start_step != start_step:
        raise ConflictError(
            "path_range_mismatch",
            f"路径起始步 {start_step} 与体起始步 {payload.start_step} 不一致",
            episode_id=episode_id,
            incoming_range=[payload.start_step, payload.start_step + len(payload.steps)],
        )
    if payload.expected_step_count is not None and payload.expected_step_count != len(
        payload.steps
    ):
        raise ConflictError(
            "range_mismatch",
            "expected_step_count 与实际步数不一致",
            episode_id=episode_id,
            incoming_range=[start_step, start_step + len(payload.steps)],
        )
    return store.submit(episode_id, payload, explicit_correct=True)


@app.get(
    "/api/episodes/{episode_id}/fragments/{start_step}",
    tags=["query"],
    summary="查片：返回该片逐步奖励/价值/TD误差/优势及读写步数",
)
def query_fragment(episode_id: str, start_step: int) -> dict[str, Any]:
    return store.query_fragment(episode_id, start_step)


@app.delete(
    "/api/episodes/{episode_id}/fragments/{start_step}",
    tags=["fragments"],
    summary="删除一个片段（用于清理/重建演示数据）",
)
def delete_fragment(episode_id: str, start_step: int) -> dict[str, Any]:
    return store.delete_fragment(episode_id, start_step)


# ---------------------------------------------------------------------------
# Built-in examples (out-of-order patch + both endings)
# ---------------------------------------------------------------------------


@app.post("/api/examples/load", tags=["examples"], summary="载入内置样例（乱序提交）")
def load_examples(dataset: str = "all") -> dict[str, Any]:
    if dataset not in examples.DATASETS:
        raise StoreError(
            "unknown_dataset",
            f"未知 dataset={dataset!r}；可选 {sorted(examples.DATASETS)}",
        )
    loaded: list[dict[str, Any]] = []
    gap_info: dict[str, Any] | None = None
    for eid in examples.DATASETS[dataset]:
        spec = examples.get_episode(eid)
        if dataset == "gap" or (dataset == "all" and eid == "arm-grasp-gap-demo"):
            # Gap scenario: withhold the middle patch so the page can patch it.
            payloads = spec.gapped_payloads()
            missing = spec.missing_fragment()
            if missing is not None:
                gap_info = {
                    "episode_id": eid,
                    "missing_fragment": missing.payload(),
                    "missing_range": missing.range if hasattr(missing, "range") else [
                        missing.start,
                        missing.end_step,
                    ],
                }
        else:
            payloads = spec.ordered_payloads()
        actions = []
        for p in payloads:
            res = store.submit(eid, FragmentIn(**p), explicit_correct=False)
            actions.append(
                {
                    "start_step": p["start_step"],
                    "action": res["action"],
                    "statuses": [
                        a["status"]
                        for a in res["affected_queries"]
                        if a["start_step"] == p["start_step"]
                    ],
                }
            )
        loaded.append(
            {
                "episode_id": eid,
                "title": spec.title,
                "submissions": actions,
            }
        )
    return {"loaded": loaded, "gap": gap_info, "stats": store.stats_dict()}


@app.post(
    "/api/examples/apply-correction/{episode_id}",
    tags=["examples"],
    summary="应用内置的“更正末段”脚本（同范围重报）",
)
def apply_example_correction(episode_id: str) -> dict[str, Any]:
    if episode_id not in examples.EPISODES:
        raise NotFoundError(
            "example_not_found",
            f"没有内置样例 {episode_id!r}",
            episode_id=episode_id,
        )
    spec = examples.get_episode(episode_id)
    if not spec.correction:
        raise StoreError(
            "no_correction", f"样例 {episode_id} 没有更正脚本", episode_id=episode_id
        )
    payload = FragmentIn(**spec.correction["payload"])
    result = store.submit(episode_id, payload, explicit_correct=False)
    return {
        "change": spec.correction["change"],
        "submit": {
            "action": result["action"],
            "fragment": result["fragment"],
            "affected_queries": result["affected_queries"],
        },
    }


# ---------------------------------------------------------------------------
# Static dashboard
# ---------------------------------------------------------------------------

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
