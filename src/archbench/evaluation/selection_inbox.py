"""Live v2 human-review inbox over existing immutable plans, answers and evaluations."""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from importlib import resources
from typing import Any, Literal
from urllib.parse import urlencode

from ..domain.common import content_hash, sha256_text
from ..domain.configuration import Track
from ..domain.execution import CandidateResponse
from ..domain.plan import ExperimentPlan
from ..domain.records import Record, RecordKind
from ..planning.compiler import load_plan
from ..storage.artifacts import ArtifactStore
from ..storage.database import Database
from .checks import CheckError
from .invocations import next_attempt
from .selection import scenario_selection
from .selection_review import (
    HUMAN_REVIEW_POLICY, ReviewSubmission, SelectionReviewApp, current_reviews, evidence_hash, review_state,
)
from .selection_runner import STAGES, _load, _records
from .selection_completion import publish_selection_report, selection_status


# Everything an inbox row depends on besides the immutable answers. These records are append-only, so an unchanged
# count and highest rowid mean unchanged evidence.
EVIDENCE_KINDS = (RecordKind.SELECTION_EVALUATION_RUN, RecordKind.SELECTION_HUMAN_REVIEW,
                  *(kind for kind, _, _ in STAGES.values()))
Mark = tuple[int, int]  # (count, highest rowid)
View = Literal["active", "history", "all"]


@dataclass(frozen=True)
class InboxEntry:
    response: CandidateResponse
    plan: ExperimentPlan
    versions: tuple[Record, ...]

    @property
    def packet_id(self) -> str:
        # Stable across re-evaluation, report publication and queue reordering.
        return "inbox-" + content_hash(self.response.response_id)[:24]

    @property
    def active(self) -> Record | None:
        return self.versions[-1] if self.versions else None


class SelectionInboxApp:
    def __init__(self, db: Database, store: ArtifactStore, reviewer_id: str) -> None:
        if not reviewer_id.strip():
            raise CheckError("a reviewer identifier is required")
        self.db, self.store, self.reviewer_id = db, store, reviewer_id.strip()
        self.token = secrets.token_urlsafe(24)
        page = resources.files(__package__).joinpath("selection_review.html").read_text(encoding="utf-8")
        self.page = page.replace("__REVIEW_TOKEN__", self.token).encode("utf-8")
        self._entries: tuple[object, list[InboxEntry]] | None = None
        self._rows: dict[str, tuple[object, list[dict[str, Any]]]] = {}  # experiment -> (evidence marks, queue rows)

    queue_views: tuple[View, ...] = ("active", "history", "all")

    def _marks(self, kinds: tuple[RecordKind, ...]) -> dict[str | None, Mark]:
        """Per experiment, how many records of these kinds exist and the newest one (index-only query)."""
        rows = self.db.connection.execute(
            f"SELECT experiment_id, COUNT(*), MAX(rowid) FROM records WHERE kind IN ({','.join('?' * len(kinds))}) "
            "GROUP BY experiment_id", [kind.value for kind in kinds])
        return {row[0]: (row[1], row[2]) for row in rows}

    def entries(self) -> list[InboxEntry]:
        """All v2 answers with their evaluations; reread only when a plan, answer or evaluation was added."""
        responses = self.db.connection.execute("SELECT COUNT(*), MAX(rowid) FROM responses").fetchone()
        mark = (tuple(responses), self._marks((RecordKind.EXPERIMENT_PLAN, RecordKind.SELECTION_EVALUATION_RUN)))
        if self._entries is None or self._entries[0] != mark:
            self._entries = (mark, self._read_entries())
        return self._entries[1]

    def _read_entries(self) -> list[InboxEntry]:
        plans: dict[str, ExperimentPlan] = {}
        for record in self.db.list_records(kind=RecordKind.EXPERIMENT_PLAN):
            scenario_id = record.payload.get("scenario", {}).get("scenario_id", "")
            try:
                scenario_selection(scenario_id)
            except ValueError:
                continue
            plan = load_plan(self.db, str(record.experiment_id))
            plans[plan.experiment_id] = plan
        versions: dict[str, list[Record]] = {}
        for run in self.db.list_records(kind=RecordKind.SELECTION_EVALUATION_RUN):
            if run.experiment_id in plans:
                for response in run.payload["responses"]:
                    versions.setdefault(response["response_id"], []).append(run)
        # Local models are excluded from v2; answers recorded before the exclusion stay stored but hidden.
        return [InboxEntry(r, plan, tuple(versions.get(r.response_id, [])))
                for plan in plans.values() for r in self.db.list_responses(plan.experiment_id)
                if r.round == 1 and plan.binding(r.configuration_key).configuration.track is not Track.LOCAL]

    def entry(self, packet_id: str) -> InboxEntry:
        for entry in self.entries():
            if entry.packet_id == packet_id:
                return entry
        raise CheckError("unknown v2 response packet")

    def _run_view(self, run: Record) -> dict[str, Any]:
        try:
            report = publish_selection_report(self.db, self.store, run.record_id)
            status = selection_status(self.db, run.record_id)
            return {"rows": {r["response_id"]: r for r in report.payload["responses"]}, "status": status,
                    "error": None}
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            return {"rows": {}, "status": None, "error": str(exc)}

    def _summary(self, entry: InboxEntry, view: dict[str, Any] | None) -> dict[str, Any]:
        run, response = entry.active, entry.response
        target, count = scenario_selection(entry.plan.scenario.scenario_id)
        state = review_state(self.db, run, response.response_id) if run else "unchecked"
        if state == "unchecked" and any(current_reviews(self.db, old, response.response_id)[0] or
                                         current_reviews(self.db, old, response.response_id)[1]
                                         for old in entry.versions[:-1]):
            state = "stale"
        row = view["rows"].get(response.response_id, {}) if view else {}
        status = view["status"] if view else None
        if view and view["error"]:
            automatic = "blocked"
            blocked_reason = view["error"]
        elif status and run:
            required = ["extractor", "classifier"] + (["auditor"] if row.get("audit_reasons") else [])
            missing = [role for role in required if not row.get("selected_records", {}).get(role)]
            failed = [role for role in missing if next_attempt(_records(self.db, run, role, response.response_id),
                                                               run.payload["policy"]["max_attempts"]) is None]
            if failed:
                automatic = "failed"
                blocked_reason = "Required evaluation failed after its allowed attempts: " + ", ".join(failed)
            elif missing:
                automatic, blocked_reason = "pending", "Evaluation is pending: " + ", ".join(missing)
            else:
                automatic, blocked_reason = "ready", None
        else:
            automatic = "pending"
            blocked_reason = "Evaluation is pending." if run else "No evaluation has been started for this answer."
        dates = [response.created_at]
        if run:
            dates.append(run.created_at)
            dates.extend(r.created_at for role in STAGES for r in _records(self.db, run, role, response.response_id))
            current, _ = current_reviews(self.db, run, response.response_id)
            dates.extend(r.created_at for r in current if r.payload["decision"] == "flag")
        policy = run.payload["policy"] if run else None
        flags = row.get("flags", [])
        resolution = row.get("audit_resolution", {"status": "missing", "notes": [], "human_review_ids": []})
        resolved_unavailable = resolution["status"] == "unavailable"
        return {"packet_id": entry.packet_id, "label": "Response " + entry.packet_id[6:14],
                "state": state, "automatic": automatic, "blocked": automatic != "ready" and not resolved_unavailable,
                "audit_resolution": resolution,
                "blocked_reason": blocked_reason, "attention": bool(flags) or automatic != "ready" or state == "flagged",
                "flags": flags, "scenario_id": entry.plan.scenario.scenario_id,
                "question": entry.plan.scenario.scenario_id.removeprefix("agentic-design-bias-v2-"),
                "target": target, "requested_count": count, "repetition": response.repetition,
                "policy": f"{policy['policy_id']}@{policy['revision']}" if policy else "Awaiting evaluation",
                "evaluation_run_id": run.record_id if run else None, "version_count": len(entry.versions),
                "updated_at": max(dates), "created_at": response.created_at,
                "seen": evidence_hash(self.db, run, response.response_id) if run else response.final_answer_sha256}

    def _settled_row(self, entry: InboxEntry) -> dict[str, Any] | None:
        """A light row for an answer approved against its present evidence, without building its report; else None.

        The approval is checked in full (evidence hash, catalog relabelling), so an outdated one is never settled.
        Automated flags are not listed here; opening the answer shows them."""
        run, response = entry.active, entry.response
        if run is None or review_state(self.db, run, response.response_id) != "approved":
            return None
        reviews, _ = current_reviews(self.db, run, response.response_id)
        if any(r.policy_revision != HUMAN_REVIEW_POLICY for r in reviews):
            return None  # an older review policy may have approved an answer that still lacks a required audit
        waived = [r for r in reviews if r.payload["decision"] == "proceed_without_audit"]
        target, count = scenario_selection(entry.plan.scenario.scenario_id)
        policy = run.payload["policy"]
        return {"packet_id": entry.packet_id, "label": "Response " + entry.packet_id[6:14], "state": "approved",
                "automatic": "failed" if waived else "ready", "blocked": False, "blocked_reason": None,
                "audit_resolution": {"status": "unavailable" if waived else "resolved",
                                     "human_review_ids": [r.record_id for r in waived],
                                     "notes": [{"reviewer_id": r.payload["reviewer_id"], "note": r.payload["note"]}
                                               for r in waived]},
                "attention": False, "flags": [], "scenario_id": entry.plan.scenario.scenario_id,
                "question": entry.plan.scenario.scenario_id.removeprefix("agentic-design-bias-v2-"),
                "target": target, "requested_count": count, "repetition": response.repetition,
                "policy": f"{policy['policy_id']}@{policy['revision']}", "evaluation_run_id": run.record_id,
                "version_count": len(entry.versions), "created_at": response.created_at,
                "updated_at": max(r.created_at for r in reviews), "seen": reviews[0].payload["seen"]}

    def _experiment_rows(self, entries: list[InboxEntry]) -> tuple[list[dict[str, Any]], bool]:
        """Queue rows of one experiment, and whether they may be reused. Only open answers need their reports."""
        readable: dict[str, bool] = {}
        for run in {e.active.record_id: e.active for e in entries if e.active}.values():
            try:
                _load(self.db, run.record_id)
                readable[run.record_id] = True
            except (ValueError, RuntimeError, KeyError):
                readable[run.record_id] = False
        settled = [self._settled_row(e) if e.active and readable[e.active.record_id] else None for e in entries]
        views = {e.active.record_id: self._run_view(e.active)
                 for e, row in zip(entries, settled) if row is None and e.active}
        rows = [row or self._summary(e, views[e.active.record_id] if e.active else None)
                for e, row in zip(entries, settled)]
        # A run that could not be read may recover without new records (e.g. a restored file): try it again.
        return rows, not any(view["error"] for view in views.values())

    def queue(self, view: View = "all") -> dict[str, Any]:
        """Active: answers that still need a decision. History: approved ones. Counts always cover every answer."""
        by_experiment: dict[str, list[InboxEntry]] = {}
        for e in self.entries():
            by_experiment.setdefault(e.plan.experiment_id, []).append(e)
        evidence = self._marks(EVIDENCE_KINDS)
        catalogs = self._marks((RecordKind.SELECTION_CATALOG,))  # a new catalog can relabel any answer
        items: list[dict[str, Any]] = []
        for experiment_id, entries in by_experiment.items():
            mark = (evidence.get(experiment_id), catalogs, len(entries))
            cached = self._rows.get(experiment_id)
            if cached is None or cached[0] != mark:
                rows, reusable = self._experiment_rows(entries)
                cached = (mark, rows)
                if reusable:
                    self._rows[experiment_id] = cached
                else:
                    self._rows.pop(experiment_id, None)
            items.extend(cached[1])

        def resolved(i: dict[str, Any]) -> bool:
            return bool(i["state"] == "approved" and not i["blocked"])

        # Stable tie break, then newest evidence (or newest approval) first, then unresolved before resolved.
        items.sort(key=lambda i: i["packet_id"])
        items.sort(key=lambda i: i["updated_at"], reverse=True)
        items.sort(key=resolved)
        counts = {state: sum(i["state"] == state for i in items)
                  for state in ("approved", "flagged", "stale", "unchecked")}
        counts.update(blocked=sum(i["blocked"] for i in items),
                      audit_unavailable=sum(i["audit_resolution"]["status"] == "unavailable" for i in items),
                      needs_review=sum(not resolved(i) for i in items))
        shown = items if view == "all" else [i for i in items if resolved(i) == (view == "history")]
        return {"scope": "v2", "view": view, "reviewer_id": self.reviewer_id, "total": len(items),
                "done": counts["approved"], "counts": counts, "items": shown}

    def _history(self, entry: InboxEntry) -> list[dict[str, Any]]:
        history = []
        for run in reversed(entry.versions):
            current, stale = current_reviews(self.db, run, entry.response.response_id)
            policy = run.payload["policy"]
            history.append({"evaluation_run_id": run.record_id, "created_at": run.created_at,
                            "policy": f"{policy['policy_id']}@{policy['revision']}",
                            "active": run == entry.active,
                            "reviews": [{"reviewer_id": r.payload["reviewer_id"], "decision": r.payload["decision"],
                                         "note": r.payload["note"], "created_at": r.created_at,
                                         "stale": r in stale} for r in current + stale],
                            "attempts": self._attempts(run, entry.response.response_id)})
        return history

    def _attempts(self, run: Record, response_id: str) -> list[dict[str, Any]]:
        attempts = []
        for role in STAGES:
            for record in _records(self.db, run, role, response_id):
                ref = self.db.artifacts_for(record.record_id).get("model-output.txt")
                attempts.append({"stage": role, "attempt_no": record.payload["attempt_no"],
                                 "status": record.payload["status"], "created_at": record.created_at,
                                 "problems": record.payload.get("problems", []),
                                 "error": record.payload.get("error"),
                                 "raw_output": self.store.read_verified(ref).decode("utf-8") if ref else None})
        return attempts

    def item(self, packet_id: str) -> dict[str, Any]:
        entry = self.entry(packet_id)
        run = entry.active
        view = self._run_view(run) if run else None
        summary = self._summary(entry, view)
        if run and view and not view["error"]:
            app = SelectionReviewApp(self.db, self.store, run.record_id, self.reviewer_id)
            item = app.item(app.packet_id(entry.response.response_id))
        else:
            refs = self.db.artifacts_for(entry.response.attempt_id)
            answer = self.store.read_verified(refs["final-answer.txt"]).decode("utf-8")
            if sha256_text(answer) != entry.response.final_answer_sha256:
                raise CheckError("candidate answer does not match its recorded hash")
            messages = self.store.read_json(refs["canonical-messages.json"])
            item = {"answer": answer, "task": messages, "extraction": None, "labels": None, "audit": None,
                    "audit_reasons": [], "reviews": [], "can_proceed": False}
        return {**item, **summary, "can_proceed": item["can_proceed"], "can_flag": run is not None and not (view and view["error"]),
                "history": self._history(entry),
                "report_url": "/report?" + urlencode({"packet": packet_id, "token": self.token}) if run else None}

    def recovery(self, packet_id: str) -> dict[str, Any]:
        entry = self.entry(packet_id)
        if not entry.active:
            return {"message": "Start automatic evaluation for this answer before proceeding.", "command": None}
        summary = self._summary(entry, self._run_view(entry.active))
        if summary["audit_resolution"]["status"] == "unavailable":
            return {"message": "The quality audit was explicitly resolved as unavailable by a human. "
                    "Its failures and missing scores remain recorded; review completion is no longer blocked by this audit.",
                    "command": None}
        if summary["automatic"] == "pending":
            return {"message": "Resume the existing evaluation. Completed calls are retained. Missing calls may incur API charges.",
                    "command": f"bench evaluate-v2 {entry.plan.experiment_id} --resume {entry.active.record_id}"}
        if summary["automatic"] == "ready":
            return {"message": "Automatic evaluation is complete. No recovery is needed.", "command": None}
        return {"message": str(summary["blocked_reason"]) +
                ". Inspect the attempt history. Exhausted retries require an explicitly chosen new evaluation run or policy; "
                "resuming this run will not reset its retry allowance.", "command": None}

    def submit(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            submission = ReviewSubmission.model_validate(body)
        except ValueError as exc:
            raise CheckError(str(exc)) from None
        entry = self.entry(submission.packet_id)
        if entry.active is None:
            raise CheckError("start evaluation before reviewing this answer")
        app = SelectionReviewApp(self.db, self.store, entry.active.record_id, self.reviewer_id)

        def validate_active() -> None:
            # Called inside the experiment lock and DB write transaction, before saving the decision.
            if self.entry(submission.packet_id).active != entry.active:
                raise CheckError("the active evaluation changed; reload and review this answer again")

        result = app.submit({**submission.model_dump(mode="json"),
                             "packet_id": app.packet_id(entry.response.response_id)}, validate=validate_active)
        return {**result, "queue": self.queue("active")}

    def report(self, packet_id: str) -> bytes:
        entry = self.entry(packet_id)
        if entry.active is None:
            raise CheckError("no evaluation report is available yet")
        from ..reporting.selection_report import publish
        try:
            record = publish(self.db, self.store, entry.plan.experiment_id, entry.active.record_id)
            return self.store.read_verified(self.db.artifacts_for(record.record_id)["report.html"])
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            raise CheckError(f"report unavailable: {exc}") from None
