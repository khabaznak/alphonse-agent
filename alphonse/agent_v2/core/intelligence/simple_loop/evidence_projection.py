"""Decision-sized, source-linked evidence without a new evidence store.

The caller supplies durable source references, an actor-scoped access check, and
an existing authorized source loader. Sources must be atomic visibility units;
never wrap mixed-audience data in a single source. Project immediately before
provider use and re-run the projection after any authority or evidence change.
This module does not itself authorize actors or make provider calls.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import sqlite3
from typing import Callable, Iterable

from alphonse.agent_v2.core.intelligence.context_projection import Record, assemble

# Smaller is selected first. Mandatory sources always precede optional sources.
_KIND_ORDER = {
    "goal": 0,
    "constraint": 1,
    "effect": 2,
    "current_result": 3,
    "observation": 4,
}
_REQUIRED_KINDS = frozenset({"goal", "constraint", "effect", "current_result"})
_COVERAGE_TEXT = (
    "Coverage applies only to selected sources, not all relevant evidence. "
    "Missing, omitted, clipped or unavailable evidence proves neither absence "
    "nor outcome. Expand authorized sources as needed."
)


@dataclass(frozen=True)
class EvidenceSource:
    """Reference to one actor-authorized, indivisible source.

    `truncated` describes clipping by the producer, not this projection;
    incomplete evidence must not be used as if it were a complete observation.
    `required` may make additional observations mandatory; goal, constraints,
    effect state and current results are always mandatory when supplied.
    """

    source_id: str
    kind: str
    required: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class EvidenceProjection:
    text: str
    manifest: dict


class EvidenceAccessError(PermissionError):
    """A required source could not be authorized or safely loaded."""


def observation_excerpt(text: str, limit: int) -> str:
    """Keep both ends of a long observation without inventing a summary."""
    data = text.encode('utf-8')
    if len(data) <= limit:
        return text
    notice = '\n[... observation excerpted ...]\n'
    if limit <= len(notice):
        return notice[:max(0, limit)]
    content_bytes = limit - len(notice)
    head = content_bytes * 3 // 4
    tail = content_bytes - head
    return data[:head].decode('utf-8', errors='ignore') + notice + data[-tail:].decode('utf-8', errors='ignore')


def project_evidence(
    sources: Iterable[EvidenceSource], *, actor: str, budget: int | None,
    authorize: Callable[[str, str], bool],
    load: Callable[[str, str], str],
    compact: Callable[[str, str], str] | None = None,
    coalesce: Callable[[dict[str, str]], dict[str, str]] | None = None,
) -> EvidenceProjection:
    """Project accessible sources within an optional UTF-8-byte budget.

    Owner decisions defer sizing to the token check on the complete serialized request.

    The manifest contains source IDs and coverage metadata, never source content.
    Inaccessible optional source identifiers are not disclosed. The loader must
    return a source at the same actor-scoped authorization boundary and must not
    include credentials or material from other visibility units. An authorization
    callback failure is treated as denial. Required denial or loader failure stops
    the projection. Compaction marks observation excerpts and binds them to the
    original view for freshness checks. Expansion uses this same function with requested source refs,
    so access is checked again rather than trusting an earlier manifest.
    """
    if not isinstance(actor, str) or not actor.strip():
        raise ValueError("evidence_actor_required")
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("evidence_budget_invalid")
    rows = list(sources)
    if any(not isinstance(row, EvidenceSource) or not isinstance(row.source_id, str)
           or not row.source_id.strip() or row.source_id == "projection:coverage"
           or row.kind not in _KIND_ORDER for row in rows):
        raise ValueError("evidence_source_invalid")
    if len({row.source_id for row in rows}) != len(rows):
        raise ValueError("evidence_source_duplicate")
    if not any(row.kind == "goal" for row in rows):
        raise ValueError("evidence_goal_required")
    records = [Record("projection:coverage", "Evidence coverage", _COVERAGE_TEXT, True)]
    loaded: dict[str, EvidenceSource] = {}
    denied_count = 0
    unavailable_count = 0
    compacted = {}

    def allowed(row: EvidenceSource) -> bool:
        try:
            return authorize(actor, row.source_id) is True
        except Exception:
            return False

    for row in sorted(rows, key=lambda value: _KIND_ORDER[value.kind]):
        required = row.required or row.kind in _REQUIRED_KINDS
        if not allowed(row):
            if required:
                raise EvidenceAccessError("required_evidence_denied")
            denied_count += 1
            continue
        try:
            content = load(actor, row.source_id)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("evidence_empty")
        except Exception as exc:
            if required:
                code = ("required_evidence_storage_unavailable" if isinstance(exc, sqlite3.Error)
                        else "required_evidence_unavailable")
                raise EvidenceAccessError(code) from None
            unavailable_count += 1
            continue
        # A source can be revoked while it is loaded. Do not return its contents.
        if not allowed(row):
            if required:
                raise EvidenceAccessError("required_evidence_denied")
            denied_count += 1
            continue
        if row.truncated and required:
            raise EvidenceAccessError("required_evidence_incomplete")
        if row.truncated:
            content = "[Producer marked this source as truncated.]\n" + content
        if compact is not None and row.kind == 'observation':
            excerpt = compact(row.source_id, content)
            if excerpt != content:
                compacted[row.source_id] = hashlib.sha256(content.encode('utf-8')).hexdigest()
                content = excerpt
        records.append(Record(row.source_id, row.kind.replace("_", " ").title(), content, required))
        loaded[row.source_id] = row

    # Revalidate after all loading: later loads may have changed access to an
    # earlier source. The caller must still fence authorization at provider use.
    for source_id, row in list(loaded.items()):
        if not allowed(row):
            if row.required or row.kind in _REQUIRED_KINDS:
                raise EvidenceAccessError("required_evidence_denied")
            denied_count += 1
            del loaded[source_id]
            compacted.pop(source_id, None)
            records = [record for record in records if record.source_id != source_id]

    # Share only text which survives compaction and must be in this view.
    # A duplicate cannot rely on an optional record which might be dropped.
    if coalesce is not None:
        required_views = {r.source_id: r.text for r in records if r.required
                          and r.source_id in loaded and loaded[r.source_id].kind == 'observation'}
        changes = coalesce(required_views)
        records = [replace(r, text=changes[r.source_id])
                   if r.source_id in required_views and r.source_id in changes else r for r in records]

    # Coverage is sent to the decision maker as a required source, not merely
    # attached to telemetry. Account for its exact bytes in the same budget.
    # Omitted authorized IDs permit targeted expansion. Withheld IDs never do.
    coverage = None
    seen = set()
    while True:
        details = "" if coverage is None else "\n" + json.dumps(coverage, ensure_ascii=True, sort_keys=True)
        records[0] = Record("projection:coverage", "Evidence coverage", _COVERAGE_TEXT + details, True)
        text, manifest = assemble(records, budget=budget)
        next_coverage = {
            "denied_count": denied_count,
            "unavailable_count": unavailable_count,
            "over_budget_source_ids": manifest["omitted_source_ids"],
            "producer_truncated_source_ids": [source_id for source_id, row in loaded.items() if row.truncated],
        }
        if compacted:
            next_coverage["compacted_source_ids"] = list(compacted)
        next_coverage["complete"] = not (denied_count or unavailable_count
            or next_coverage["over_budget_source_ids"] or next_coverage["producer_truncated_source_ids"] or compacted)
        if coverage == next_coverage:
            break
        fingerprint = json.dumps(next_coverage, sort_keys=True)
        if fingerprint in seen:
            # A varying coverage size must never result in an unbounded cycle.
            from alphonse.agent_v2.core.intelligence.context_projection import ContextBudgetExceeded
            raise ContextBudgetExceeded("v3_evidence_coverage_does_not_stabilize")
        seen.add(fingerprint)
        coverage = next_coverage
    for record in manifest["records"]:
        item = loaded.get(record["source_id"])
        if item is not None:
            record["source_type"] = item.kind
            record["truncated"] = item.truncated or item.source_id in compacted
    manifest.update({
        "schema_version": 1,
        "purpose": "bounded_evidence",
        "coverage": {
            "denied_count": denied_count,
            "unavailable_count": unavailable_count,
            # Denied/unavailable identities remain private, but omissions are
            # still visible as counts and cannot masquerade as complete recall.
            "omitted_count": denied_count + unavailable_count + len(manifest["omitted_source_ids"]),
            "over_budget_count": len(manifest["omitted_source_ids"]),
            "truncated_count": sum(row.truncated or row.source_id in compacted for row in loaded.values()),
            "absence_is_not_evidence": True,
            "complete": not (denied_count or unavailable_count or manifest["omitted_source_ids"]
                           or any(row.truncated for row in loaded.values()) or compacted),
        },
        "raw_context_retained": False,
    })
    if compacted:
        manifest["compacted_source_digests"] = compacted
    # Reuse the existing call-time manifest mechanism; it retains metadata only.
    from alphonse.agent_v2.core.context_manifests import remember_projection
    remember_projection(text, manifest)
    return EvidenceProjection(text, manifest)
