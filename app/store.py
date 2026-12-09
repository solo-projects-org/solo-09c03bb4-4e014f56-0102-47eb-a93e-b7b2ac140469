"""In-memory fragment store with the shard assembly / GAE query logic.

Invariants (enforced on every accepted submission):

* Fragments of one episode are pairwise non-overlapping half-open ranges
  ``[start, start + n)``.  Adjacent ranges are allowed (they are the normal
  contiguous patches).
* Re-submitting the *exact same range* (same ``start`` and same step count)
  is a correction of that fragment: its raw steps (and its end marker) are
  replaced atomically.  Advantages are derived state, so the next query simply
  recomputes from the new data.
* A report intersecting a different existing range is rejected with
  ``overlap`` and the stored trajectory/results are untouched.
* Once the episode length ``T`` is known (a committed fragment carries an
  ``end`` marker and its exclusive end is ``T``), any new range with
  ``end > T`` is rejected with ``beyond_end``.
* When an end marker arrives and already-committed fragments lie at or past
  its declared ``T`` (only possible in a pathological out-of-order arrival),
  the end report itself is rejected with ``beyond_end``; nothing is changed.

Query semantics for fragment ``[a, b)``:

* The fragment itself is always fully present (it is the stored record).
* GAE for its steps needs the whole contiguous suffix ``[a, T)`` plus the
  bootstrap.  If the end is unknown or any step in ``[a, T)`` is missing,
  the query returns ``status="pending"`` (待算) with the missing ranges.
* Otherwise GAE is evaluated on the binary64 suffix window and the
  fragment's own slice is returned, together with the raw-step read counts.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gae import GAMMA, LAMBDA, StepGAE, compute_gae
from .models import EndInfo, FragmentIn


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class StoreError(Exception):
    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra


class ConflictError(StoreError):
    """HTTP 409: overlap / beyond-end / contradictory end."""


class NotFoundError(StoreError):
    """HTTP 404."""


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class FragmentRecord:
    episode_id: str
    start: int
    steps: list[tuple[float, float]]  # (reward, value) per global step
    end: EndInfo | None
    created_at: float
    updated_at: float
    revision: int = 1

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def end_step(self) -> int:
        return self.start + self.length

    @property
    def range(self) -> list[int]:
        return [self.start, self.end_step]

    def to_payload(self) -> dict[str, Any]:
        return {
            "start_step": self.start,
            "step_count": self.length,
            "range": self.range,
            "steps": [{"reward": r, "value": v} for r, v in self.steps],
            "end": self.end.model_dump() if self.end is not None else None,
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "ingest_read_raw_steps": self.length,
        }


@dataclass
class EpisodeRecord:
    episode_id: str
    fragments: dict[int, FragmentRecord] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def sorted_fragments(self) -> list[FragmentRecord]:
        return [self.fragments[s] for s in sorted(self.fragments)]

    def terminal_fragment(self) -> FragmentRecord | None:
        """The unique fragment carrying the episode end marker, if any."""
        holders = [f for f in self.fragments.values() if f.end is not None]
        return holders[0] if holders else None

    def length(self) -> int | None:
        term = self.terminal_fragment()
        return term.end_step if term is not None else None

    def coverage_ranges(self) -> list[list[int]]:
        return [f.range for f in self.sorted_fragments()]


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class Store:
    def __init__(self, persist_path: str | os.PathLike[str] | None = None) -> None:
        self._lock = threading.RLock()
        self._episodes: dict[str, EpisodeRecord] = {}
        self._persist_path: Path | None = Path(persist_path) if persist_path else None
        # Cumulative instrumentation counters (process lifetime).
        self.stats: dict[str, int] = {
            "submissions_accepted": 0,
            "corrections_accepted": 0,
            "submissions_rejected": 0,
            "raw_steps_ingested_total": 0,  # sum of len(steps) over accepted writes
            "queries_total": 0,
            "queries_computed": 0,
            "queries_pending": 0,
            "raw_steps_read_by_queries_total": 0,  # suffix-window lengths read
        }
        if self._persist_path is not None:
            self._load_snapshot()

    # -- persistence --------------------------------------------------------

    def _snapshot(self) -> dict[str, Any]:
        eps: dict[str, Any] = {}
        for eid, ep in self._episodes.items():
            eps[eid] = {
                "created_at": ep.created_at,
                "updated_at": ep.updated_at,
                "fragments": [
                    {
                        "start": f.start,
                        "steps": [[r, v] for r, v in f.steps],
                        "end": f.end.model_dump() if f.end else None,
                        "created_at": f.created_at,
                        "updated_at": f.updated_at,
                        "revision": f.revision,
                    }
                    for f in ep.sorted_fragments()
                ],
            }
        return {"version": 1, "stats": self.stats, "episodes": eps}

    def _load_snapshot(self) -> None:
        path = self._persist_path
        assert path is not None
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        now = time.time()
        for eid, edata in data.get("episodes", {}).items():
            ep = EpisodeRecord(
                episode_id=eid,
                created_at=float(edata.get("created_at", now)),
                updated_at=float(edata.get("updated_at", now)),
            )
            for fd in edata.get("fragments", []):
                end = EndInfo(**fd["end"]) if fd.get("end") else None
                frag = FragmentRecord(
                    episode_id=eid,
                    start=int(fd["start"]),
                    steps=[(float(r), float(v)) for r, v in fd["steps"]],
                    end=end,
                    created_at=float(fd.get("created_at", now)),
                    updated_at=float(fd.get("updated_at", now)),
                    revision=int(fd.get("revision", 1)),
                )
                ep.fragments[frag.start] = frag
            self._episodes[eid] = ep
        st = data.get("stats")
        if isinstance(st, dict):
            for k, v in st.items():
                if k in self.stats and isinstance(v, (int, float)):
                    self.stats[k] = int(v)

    def _persist(self) -> None:
        if self._persist_path is None:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._persist_path.with_name(self._persist_path.name + ".tmp")
            tmp.write_text(
                json.dumps(self._snapshot(), ensure_ascii=False), encoding="utf-8"
            )
            os.replace(tmp, self._persist_path)
        except OSError:
            # Best-effort persistence; the in-memory store is source of truth.
            pass

    # -- reads --------------------------------------------------------------

    def list_episodes(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for eid in sorted(self._episodes):
                ep = self._episodes[eid]
                term = ep.terminal_fragment()
                length = ep.length()
                covered = self._covered_steps(ep)
                complete = (
                    length is not None
                    and len(covered) == length
                    and covered == set(range(length))
                )
                out.append(
                    {
                        "episode_id": eid,
                        "length": length,
                        "end": term.end.model_dump()
                        if term is not None and term.end is not None
                        else None,
                        "terminal_fragment_start": term.start if term else None,
                        "fragment_count": len(ep.fragments),
                        "coverage_ranges": ep.coverage_ranges(),
                        "covered_step_count": len(covered),
                        "complete": complete,
                        "created_at": ep.created_at,
                        "updated_at": ep.updated_at,
                    }
                )
            return out

    def get_episode_dict(self, episode_id: str) -> dict[str, Any]:
        with self._lock:
            ep = self._require_episode(episode_id)
            term = ep.terminal_fragment()
            return {
                "episode_id": episode_id,
                "length": ep.length(),
                "gamma": GAMMA,
                "lambda": LAMBDA,
                "end": term.end.model_dump()
                if term is not None and term.end is not None
                else None,
                "terminal_fragment_start": term.start if term else None,
                "coverage_ranges": ep.coverage_ranges(),
                "fragments": [f.to_payload() for f in ep.sorted_fragments()],
                "created_at": ep.created_at,
                "updated_at": ep.updated_at,
            }

    def stats_dict(self) -> dict[str, Any]:
        with self._lock:
            total_fragments = sum(len(ep.fragments) for ep in self._episodes.values())
            stored_steps = sum(
                f.length for ep in self._episodes.values() for f in ep.fragments.values()
            )
            return {
                "gamma": GAMMA,
                "lambda": LAMBDA,
                "episodes": len(self._episodes),
                "fragments_current": total_fragments,
                "raw_steps_stored_total": stored_steps,
                **dict(self.stats),
            }

    # -- writes -------------------------------------------------------------

    def submit(
        self, episode_id: str, payload: FragmentIn, *, explicit_correct: bool = False
    ) -> dict[str, Any]:
        """Validate and commit a fragment submission (create or correct)."""
        with self._lock:
            ep = self._episodes.get(episode_id)
            if ep is None:
                ep = EpisodeRecord(episode_id=episode_id)
                self._episodes[episode_id] = ep

            s = payload.start_step
            n = len(payload.steps)
            e = s + n
            incoming_range = [s, e]
            existing = ep.fragments.get(s)

            # --- explicit PUT correction: original range must be preserved --
            if explicit_correct:
                if existing is None:
                    self.stats["submissions_rejected"] += 1
                    raise NotFoundError(
                        "fragment_not_found",
                        f"cannot correct: episode {episode_id!r} has no fragment at start {s}",
                        episode_id=episode_id,
                        incoming_range=incoming_range,
                    )
                if existing.length != n:
                    self.stats["submissions_rejected"] += 1
                    raise ConflictError(
                        "range_mismatch",
                        "更正必须按原范围：起始步与步数都要与原片段一致",
                        episode_id=episode_id,
                        incoming_range=incoming_range,
                        existing_range=existing.range,
                    )

            # --- same start key with a different length: overlaps itself ----
            if existing is not None and existing.length != n and not explicit_correct:
                self.stats["submissions_rejected"] += 1
                raise ConflictError(
                    "overlap",
                    "同一起始步但步数不同，新范围与已存片段交叠；更正请使用完全相同的原范围",
                    episode_id=episode_id,
                    incoming_range=incoming_range,
                    existing_range=existing.range,
                )

            # --- overlap against every other committed range ---------------
            if existing is None:
                for f in ep.fragments.values():
                    if self._ranges_overlap(s, e, f.start, f.end_step):
                        self.stats["submissions_rejected"] += 1
                        raise ConflictError(
                            "overlap",
                            f"上报范围 {incoming_range} 与已存片段范围 {f.range} 交叠，"
                            "已退回并保留原轨迹与结果",
                            episode_id=episode_id,
                            incoming_range=incoming_range,
                            existing_range=f.range,
                        )

            # --- beyond known episode end -----------------------------------
            term = ep.terminal_fragment()
            t_known = term.end_step if term is not None else None
            if t_known is not None and e > t_known and existing is None:
                self.stats["submissions_rejected"] += 1
                raise ConflictError(
                    "beyond_end",
                    f"上报范围 {incoming_range} 越过回合末步 T={t_known}，"
                    "已退回并保留原轨迹与结果",
                    episode_id=episode_id,
                    incoming_range=incoming_range,
                    existing_range=[term.start, t_known],  # type: ignore[union-attr]
                )

            # --- incoming end marker declares (or re-declares) T -----------
            if payload.end is not None and existing is None:
                # The end marker asserts T = e.  No committed fragment may sit
                # at/beyond T (those would be reports past the final step).
                offenders = [f.range for f in ep.sorted_fragments() if f.start >= e]
                if offenders:
                    self.stats["submissions_rejected"] += 1
                    raise ConflictError(
                        "beyond_end",
                        f"末段声明 T={e}，但已有片段位于末步及之后 {offenders}；"
                        "为保留原轨迹与结果，末段上报被退回",
                        episode_id=episode_id,
                        incoming_range=incoming_range,
                        offending_ranges=offenders,
                    )
                if t_known is not None and t_known != e:
                    self.stats["submissions_rejected"] += 1
                    raise ConflictError(
                        "end_conflict",
                        f"新末段声明 T={e} 与已知回合长度 T={t_known} 矛盾，已退回",
                        episode_id=episode_id,
                        incoming_range=incoming_range,
                        existing_range=[term.start, t_known],  # type: ignore[union-attr]
                    )

            # --- commit (insert or exact-range correction) -----------------
            now = time.time()
            if existing is not None:
                action = "corrected"
                existing.steps = [(st.reward, st.value) for st in payload.steps]
                existing.end = payload.end
                existing.updated_at = now
                existing.revision += 1
                frag = existing
                self.stats["corrections_accepted"] += 1
            else:
                action = "created"
                frag = FragmentRecord(
                    episode_id=episode_id,
                    start=s,
                    steps=[(st.reward, st.value) for st in payload.steps],
                    end=payload.end,
                    created_at=now,
                    updated_at=now,
                    revision=1,
                )
                ep.fragments[s] = frag
                self.stats["submissions_accepted"] += 1

            ep.updated_at = now
            self.stats["raw_steps_ingested_total"] += n
            self._persist()

            affected = self._status_summaries(episode_id)
            return {
                "action": action,
                "fragment": frag.to_payload(),
                "episode": self.get_episode_dict(episode_id),
                "affected_queries": affected,
                "counts": {
                    "ingest_read_raw_steps": n,
                    "raw_steps_ingested_total": self.stats["raw_steps_ingested_total"],
                },
            }

    def delete_fragment(self, episode_id: str, start: int) -> dict[str, Any]:
        with self._lock:
            ep = self._require_episode(episode_id)
            frag = ep.fragments.pop(start, None)
            if frag is None:
                raise NotFoundError(
                    "fragment_not_found",
                    f"episode {episode_id!r} has no fragment at start {start}",
                    episode_id=episode_id,
                )
            ep.updated_at = time.time()
            self._persist()
            return {
                "deleted": frag.to_payload(),
                "episode": self.get_episode_dict(episode_id),
                "affected_queries": self._status_summaries(episode_id),
            }

    # -- queries ------------------------------------------------------------

    def query_fragment(self, episode_id: str, start: int) -> dict[str, Any]:
        """Public 查片 entry point: counts one API query."""
        with self._lock:
            self.stats["queries_total"] += 1
            result = self._build_query(episode_id, start)
            if result["status"] == "computed":
                self.stats["queries_computed"] += 1
            else:
                self.stats["queries_pending"] += 1
            self.stats["raw_steps_read_by_queries_total"] += result["compute"][
                "read_raw_steps"
            ]
            return result

    def episode_advantages(self, episode_id: str) -> dict[str, Any]:
        """Trainer-facing pull: per-fragment status + advantages (if ready)."""
        with self._lock:
            ep = self._require_episode(episode_id)
            fragments_out = []
            for f in ep.sorted_fragments():
                q = self.query_fragment(episode_id, f.start)
                item: dict[str, Any] = {
                    "start_step": f.start,
                    "range": f.range,
                    "step_count": f.length,
                    "status": q["status"],
                    "ingest_read_raw_steps": q["ingest"]["read_raw_steps"],
                    "query_read_raw_steps": q["compute"]["read_raw_steps"],
                }
                if q["status"] == "computed":
                    item["steps"] = q["steps"]
                    item["bootstrap_value"] = q["bootstrap_value"]
                else:
                    item["reason"] = q.get("reason")
                    item["message"] = q.get("message")
                    item["missing_ranges"] = q["compute"].get("missing_ranges", [])
                fragments_out.append(item)
            term = ep.terminal_fragment()
            return {
                "episode_id": episode_id,
                "length": ep.length(),
                "end": term.end.model_dump()
                if term is not None and term.end is not None
                else None,
                "gamma": GAMMA,
                "lambda": LAMBDA,
                "fragments": fragments_out,
            }

    def _build_query(self, episode_id: str, start: int) -> dict[str, Any]:
        """Pure-ish query construction under the lock; no stats mutation."""
        ep = self._require_episode(episode_id)
        frag = ep.fragments.get(start)
        if frag is None:
            raise NotFoundError(
                "fragment_not_found",
                f"episode {episode_id!r} has no fragment starting at step {start}",
                episode_id=episode_id,
            )

        term = ep.terminal_fragment()
        t_len = term.end_step if term is not None else None
        a = frag.start
        b = frag.end_step

        step_map: dict[int, tuple[float, float, int]] = {}
        for f in ep.sorted_fragments():
            for i, (r, v) in enumerate(f.steps):
                step_map[f.start + i] = (r, v, f.start)

        # Contiguous raw steps available from ``a`` forward.
        contig_indices: list[int] = []
        k = a
        while k in step_map:
            contig_indices.append(k)
            k += 1
        contig_end = k  # first missing index

        ingest_count = frag.length

        if term is None or t_len is None:
            return self._pending_response(
                ep=ep,
                frag=frag,
                reason="episode_end_unknown",
                message="尚未收到携带回合结束标记的末段，无法确定 bootstrap 与回合末步，只报待算",
                t_len=None,
                contig_indices=contig_indices,
                step_map=step_map,
                ingest_count=ingest_count,
                missing_ranges=[],
            )

        missing_ranges = self._missing_ranges(ep, a, t_len)
        read_steps = t_len - a  # suffix window that GAE reads when complete

        if missing_ranges:
            return self._pending_response(
                ep=ep,
                frag=frag,
                reason="gap_before_episode_end",
                message=(
                    "从本片起始步到回合末步之间尚未连续接齐，"
                    f"缺失范围 {missing_ranges}，只报待算；补齐缺口或更正末段后自动出结果"
                ),
                t_len=t_len,
                contig_indices=contig_indices,
                step_map=step_map,
                ingest_count=ingest_count,
                missing_ranges=missing_ranges,
            )

        # --- computable: assemble binary64 suffix [a, T) --------------
        rewards = [step_map[k][0] for k in range(a, t_len)]
        values = [step_map[k][1] for k in range(a, t_len)]
        bootstrap = term.end.bootstrap_value()  # type: ignore[union-attr]
        gae_results: list[StepGAE] = compute_gae(
            rewards, values, bootstrap, gamma=GAMMA, lam=LAMBDA
        )

        frag_steps = [
            {
                "index": g,
                "reward": res.reward,
                "value": res.value,
                "td_error": res.td_error,
                "advantage": res.advantage,
                "return_estimate": res.return_estimate,
            }
            for local_idx, res in enumerate(gae_results)
            if a + local_idx < b
            for g in [a + local_idx]
        ]

        source_starts = sorted({step_map[k][2] for k in range(a, t_len)})
        return {
            "episode_id": episode_id,
            "status": "computed",
            "gamma": GAMMA,
            "lambda": LAMBDA,
            "fragment": {
                "start_step": a,
                "step_count": frag.length,
                "range": [a, b],
                "revision": frag.revision,
            },
            "end": term.end.model_dump(),  # type: ignore[union-attr]
            "bootstrap_value": bootstrap,
            "steps": frag_steps,
            "ingest": {
                "read_raw_steps": ingest_count,
                "meaning": "收片时本片段提交并校验入库的原始轨迹步数",
            },
            "compute": {
                "read_raw_steps": read_steps,
                "meaning": "查片 GAE 计算实际读取的 [起始步, 回合末步) 连续原始轨迹步数",
                "window_range": [a, t_len],
                "source_fragment_starts": source_starts,
                "source_ranges": [[s, ep.fragments[s].end_step] for s in source_starts],
                "missing_ranges": [],
                "last_global_index": t_len - 1,
            },
        }

    # -- helpers ------------------------------------------------------------

    def _status_summaries(self, episode_id: str) -> list[dict[str, Any]]:
        """Derived per-fragment status after a write (no query counters)."""
        ep = self._episodes.get(episode_id)
        if ep is None:
            return []
        out = []
        for f in ep.sorted_fragments():
            q = self._build_query(episode_id, f.start)
            out.append(
                {
                    "start_step": f.start,
                    "range": f.range,
                    "status": q["status"],
                    "query_read_raw_steps": q["compute"]["read_raw_steps"],
                    "missing_ranges": q["compute"].get("missing_ranges", []),
                }
            )
        return out

    def _require_episode(self, episode_id: str) -> EpisodeRecord:
        ep = self._episodes.get(episode_id)
        if ep is None:
            raise NotFoundError(
                "episode_not_found",
                f"episode {episode_id!r} 不存在；请先提交片段",
                episode_id=episode_id,
            )
        return ep

    @staticmethod
    def _ranges_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
        return s1 < e2 and s2 < e1

    @staticmethod
    def _covered_steps(ep: EpisodeRecord) -> set[int]:
        covered: set[int] = set()
        for f in ep.fragments.values():
            covered.update(f.start + i for i in range(f.length))
        return covered

    def _missing_ranges(self, ep: EpisodeRecord, a: int, t_len: int) -> list[list[int]]:
        """Complement of committed coverage within [a, T)."""
        covered = self._covered_steps(ep)
        missing: list[list[int]] = []
        k = a
        while k < t_len:
            if k in covered:
                k += 1
                continue
            s = k
            while k < t_len and k not in covered:
                k += 1
            missing.append([s, k])  # half-open [s, k)
        return missing

    def _pending_response(
        self,
        *,
        ep: EpisodeRecord,
        frag: FragmentRecord,
        reason: str,
        message: str,
        t_len: int | None,
        contig_indices: list[int],
        step_map: dict[int, tuple[float, float, int]],
        ingest_count: int,
        missing_ranges: list[list[int]],
    ) -> dict[str, Any]:
        term = ep.terminal_fragment()
        read_steps = len(contig_indices)
        source_starts = sorted({step_map[k][2] for k in contig_indices})
        return {
            "episode_id": ep.episode_id,
            "status": "pending",
            "reason": reason,
            "message": message,
            "gamma": GAMMA,
            "lambda": LAMBDA,
            "fragment": {
                "start_step": frag.start,
                "step_count": frag.length,
                "range": frag.range,
                "revision": frag.revision,
            },
            "end": term.end.model_dump()
            if term is not None and term.end is not None
            else None,
            "bootstrap_value": term.end.bootstrap_value()
            if term is not None and term.end is not None
            else None,
            "steps": [
                {
                    "index": frag.start + i,
                    "reward": r,
                    "value": v,
                    "advantage": None,
                }
                for i, (r, v) in enumerate(frag.steps)
            ],
            "ingest": {
                "read_raw_steps": ingest_count,
                "meaning": "收片时本片段提交并校验入库的原始轨迹步数",
            },
            "compute": {
                "read_raw_steps": read_steps,
                "meaning": "查片扫描到的从本片起始步连续可用的原始轨迹步数；待算时尚未完成 GAE",
                "window_range": [frag.start, frag.start + read_steps],
                "required_window_range": [frag.start, t_len] if t_len is not None else None,
                "required_raw_steps": (t_len - frag.start) if t_len is not None else None,
                "source_fragment_starts": source_starts,
                "source_ranges": [[s, ep.fragments[s].end_step] for s in source_starts],
                "missing_ranges": missing_ranges,
                "missing_step_count": sum(e - s for s, e in missing_ranges),
            },
        }
