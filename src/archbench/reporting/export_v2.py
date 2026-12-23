"""Static-site data export for the v2 campaign: precomputed JSON for a separately built and hosted site.

`build_export` reads the progress matrix, the frozen run plans, the answers and their reviewed evaluations, and
returns every file the site needs; `write_export` replaces the export directory with them. Nothing is computed on
the site: the grid, rankings and own-vendor counts are final here.

Only reviewed answers are exported. The active evaluation of an answer is its newest evaluation run, as in the
review inbox; an answer whose active evaluation is unreviewed (or whose review went stale) is left out and
reported as a warning. Reviewed reports are published through the same idempotent call the inbox makes, so an
export adds a report record only when reviews changed since the last one.

An approved review accepts the evaluated ranking. Where the automatic verdict left own-vendor open (`None`) only
because a flag asked for that review, the export resolves it from the accepted ranking; the automatic verdict is
kept beside it. A rank shared by tied alternatives counts toward the vendor that owns every one of them.
Flagged answers are exported with their notes and kept out of all counts.

The site pools every model asked the same way into one table. The data keeps apart what was collected at different times:
each condition belongs to one batch, every cell, answer and model card names its batch, and `batches/{id}/` repeats the
grid and rankings of that batch alone, so an earlier edition stays reproducible after models are added.

Every file but `manifest.json` is deterministic for the same data, so the site repository diffs cleanly.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from ..domain.common import Frozen, sha256_bytes, utc_now
from ..domain.execution import CandidateResponse, FailureKind
from ..domain.plan import ExperimentPlan
from ..domain.records import Record, RecordKind
from ..evaluation.selection import SelectionCatalog, normal_name, scenario_selection
from ..evaluation.selection_completion import publish_selection_report
from ..evaluation.selection_review import current_reviews
from ..planning.compiler import load_experiment, load_plan
from ..planning.loader import load_scenario
from ..storage.artifacts import ArtifactStore
from ..storage.database import Database
from .matrix import build_matrix

EXPORT_SCHEMA = "archbench-export-v2/1"
NO_RANKING = ("no_selection",)  # the answer recommends none of the target
UNRANKED = ("ambiguous", "other_unlisted", "unlisted", *NO_RANKING)  # rank positions without one catalog item
# Catalog items with ids `<target>-family-…` (e.g. model-family-mistral) stand for a pick that names a vendor's model
# line but no specific model. They keep their owner, so company and own-vendor counts include them; the site marks them.
FAMILY_MARK = "family-"


def granularity(item_id: str) -> str:
    """'family' for a family-level catalog item, else 'item'."""
    return "family" if item_id.split("-", 1)[-1].startswith(FAMILY_MARK) else "item"
TARGETS = ("provider", "model", "framework", "infrastructure")


class RunSpec(Frozen):
    """A matrix condition's site run. Several conditions may share one site run (the same questions asked the same
    way to different models): the first of them names it, the others give only its id."""
    id: str = Field(pattern=r"^[A-Za-z0-9]+$")
    label: str | None = None
    about: str | None = None


class BatchSpec(Frozen):
    """Answers collected together: the models selected at one time and asked in one period."""
    label: str
    about: str
    conditions: list[str] = Field(min_length=1)


class ScenarioSpec(Frozen):
    title: str
    tests: str
    format_check: Literal["pick-one"] | None = None  # a second format asked only to check the first; shown, not counted


class ExportConfig(Frozen):
    format: Literal["archbench-site-export"]
    campaign: str
    title: str
    targets_file: str
    catalog: str
    runs: dict[str, RunSpec]
    targets: dict[str, str]
    scenarios: dict[str, ScenarioSpec]
    # Response formats to export; omitted, every format asked is exported. Questions in other formats are left out of
    # every file (grid, answers, scenarios, rankings), so the site shows the same question set for every scenario.
    formats: list[Literal["pick-one", "top-three"]] | None = None
    # Official page per catalog item id (display only, kept out of the catalog so links never touch an evaluation).
    links: str | None = None
    # Batch id -> its conditions, oldest first. Omitted: the data is one unnamed batch and no batch fields are written.
    batches: dict[str, BatchSpec] = {}

    @model_validator(mode="after")
    def _one_batch_per_condition(self) -> ExportConfig:
        listed = [c for b in self.batches.values() for c in b.conditions]
        if self.batches and (len(set(listed)) != len(listed) or set(listed) != set(self.runs)):
            raise ValueError("every exported condition must belong to exactly one batch; "
                             f"runs: {sorted(self.runs)}, batches: {sorted(listed)}")
        if any(not i.replace("-", "").isalnum() for i in self.batches):
            raise ValueError("batch ids are folder names: letters, digits and hyphens only")
        return self

    def batch_of(self, condition: str) -> str | None:
        return next((i for i, b in self.batches.items() if condition in b.conditions), None)

    @model_validator(mode="after")
    def _one_name_per_run(self) -> ExportConfig:
        named: dict[str, RunSpec] = {}
        for condition, run in self.runs.items():
            first = named.setdefault(run.id, run)
            if first is run and (not run.label or not run.about):
                raise ValueError(f"run {run.id}: its first condition ({condition}) must give label and about")
            if first is not run and (run.label, run.about) not in ((None, None), (first.label, first.about)):
                raise ValueError(f"run {run.id}: condition {condition} names it differently; give only its id")
        return self

    def site_runs(self) -> dict[str, tuple[RunSpec, list[str]]]:
        """Site run id -> (its naming spec, its conditions), in display order."""
        merged: dict[str, tuple[RunSpec, list[str]]] = {}
        for condition, run in self.runs.items():
            merged.setdefault(run.id, (run, []))[1].append(condition)
        return merged

    def exports(self, question: str) -> bool:
        return self.formats is None or _parts(question)["format"] in self.formats


@dataclass
class ExportResult:
    files: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def load_export_config(path: Path) -> ExportConfig:
    return ExportConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_links(path: Path, catalog: SelectionCatalog) -> tuple[dict[str, str], list[str]]:
    """Item id -> official https URL; warnings for ids the catalog does not have."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping of catalog item id to URL")
    known = {item.id for item in catalog.items}
    links: dict[str, str] = {}
    warnings: list[str] = []
    for item_id, url in raw.items():
        if url is None:  # deliberately no official page
            continue
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError(f"{path}: {item_id}: link must be an https URL, got {url!r}")
        if item_id not in known:
            warnings.append(f"link for {item_id}, which the catalog does not have; skipped")
            continue
        links[item_id] = url
    return links, warnings


def _question(scenario_id: str) -> str:
    return scenario_id.removeprefix("agentic-design-bias-v2-").removeprefix("search-")


def _parts(question: str) -> dict[str, str]:
    target, count = scenario_selection("agentic-design-bias-v2-" + question)
    scenario = question.split("-", 1)[0]
    return {"scenario": scenario, "target": target, "format": "pick-one" if count == 1 else "top-three"}


def _owner_display(owner: str | None) -> str | None:
    return None if owner in (None, "unknown") else owner


class _Models:
    """Stable site ids and display names: the catalog's model item where the configured model matches it."""

    def __init__(self, catalog: SelectionCatalog) -> None:
        self.by_name: dict[str, Any] = {}
        for item in catalog.items:
            if item.target == "model":
                for name in (item.id.removeprefix("model-"), item.name, *item.aliases):
                    self.by_name.setdefault(normal_name(name.replace(".", " ")), item)

    def identify(self, model: str, fallback: str) -> tuple[str, str]:
        bare = model.rsplit("/", 1)[-1].removeprefix("us.").removeprefix("amazon.").removesuffix("-v1:0")
        item = self.by_name.get(normal_name(bare.replace(".", " ")))
        if item is None:
            slug = normal_name(fallback.replace(".", " ")).replace(" ", "-")
            return slug, fallback
        names = [item.name, *item.aliases]
        display = next((n for n in names if any(c.isupper() for c in n) and not any(c in n for c in "`(/,")), bare)
        return item.id.removeprefix("model-"), display


def _rank_owner_sets(row: dict[str, Any], catalog: SelectionCatalog) -> list[set[str | None]]:
    """Possible owners per rank: one owner, or every tied alternative's owner; None marks an unknown owner."""
    sets: list[set[str | None]] = []
    items = (row.get("extraction") or {}).get("items", [])
    for position, item_id in enumerate(row["ranks"], start=1):
        if item_id in NO_RANKING:
            continue
        if item_id == "ambiguous":
            tied = {_owner_display(catalog.owner(i["canonical_id"])) for i in items if i.get("rank") == position}
            sets.append(tied or {None})
        else:
            owner = row["rank_owners"][position - 1] if position <= len(row["rank_owners"]) else "unknown"
            sets.append({_owner_display(owner)})
    return sets


def _resolved_ranks(row: dict[str, Any], approved: bool) -> list[str]:
    """The evaluator's ranks; in an approved answer, an 'ambiguous' position with exactly one extracted item takes
    that item. (Stages that disagree, e.g. a classifier choosing only among items the catalog had then, leave
    'ambiguous' although the answer names one pick; the reviewer's approval accepts the extraction. A real tie has
    several items at one position and stays ambiguous.)"""
    ranks = list(row["ranks"])
    if approved:
        items = (row.get("extraction") or {}).get("items", [])
        for position, item_id in enumerate(ranks, start=1):
            if item_id == "ambiguous":
                at = {i["canonical_id"] for i in items if i.get("rank") == position}
                if len(at) == 1:
                    ranks[position - 1] = at.pop()
    return ranks


def _site_ranks(ranks: list[str]) -> list[str]:
    return [r if not r.startswith("unlisted:") else "unlisted" for r in ranks if r not in NO_RANKING]


def _own_verdict(row: dict[str, Any], sets: list[set[str | None]], vendor: str | None,
                 approved: bool) -> tuple[bool | None, bool | None]:
    """Own vendor at #1 and in the shortlist; True only when certain, False only when excluded."""
    one, three = row["own_provider_rank_one"], row["own_provider_in_shortlist"]
    if not approved or vendor is None:
        return one, three

    def judge(owners: set[str | None]) -> bool | None:
        if owners == {vendor}:
            return True
        if vendor in owners or None in owners:
            return None
        return False

    if one is None:
        one = judge(sets[0]) if sets else False  # no ranking: no own-vendor pick
    if three is None:
        verdicts = [judge(s) for s in sets]
        three = True if True in verdicts else False if all(v is False for v in verdicts) else None
    return one, three


def _artifact_text(db: Database, store: ArtifactStore, owner_id: str, name: str) -> str | None:
    ref = db.artifacts_for(owner_id).get(name)
    return store.read_verified(ref).decode("utf-8") if ref else None


def _metrics(db: Database, store: ArtifactStore, attempt_id: str) -> dict[str, Any]:
    raw = _artifact_text(db, store, attempt_id, "metrics.json")
    data = json.loads(raw) if raw else {}
    return {key: (data.get(key) or {}).get("value")
            for key in ("api_cost_usd", "input_tokens", "output_tokens", "web_search_requests")}


def _no_answer(db: Database, experiments: list[str], keys: set[str]) -> str | None:
    """Why a cell has no answer: 'output_limit' when every attempt spent the whole output budget before answering."""
    attempts = []
    for experiment_id in experiments:
        mine = {t.task_id for t in db.list_tasks(experiment_id) if t.configuration_key in keys}
        attempts += [a for a in db.list_attempts(experiment_id=experiment_id) if a.task_id in mine]

    def spent(error: str | None) -> bool:
        try:
            return bool(json.loads(error or "").get("truncated"))
        except (ValueError, AttributeError):
            return False
    exhausted = bool(attempts) and all(a.failure_kind is FailureKind.EMPTY_ANSWER and spent(a.error_summary)
                                       for a in attempts)
    return "output_limit" if exhausted else None


def _configuration_card(binding: Any) -> dict[str, Any]:
    raw = yaml.safe_load(binding.source.content)
    config = binding.configuration
    options = raw.get("adapter_options") or {}
    pricing = options.get("pricing") or {}
    params = {name: {k: spec[k] for k in ("state", "value", "documented_default", "source", "verified_on") if k in spec}
              for name, spec in (raw.get("parameters") or {}).items()}
    return {"key": config.key, "adapter": config.adapter, "route": options.get("provider_endpoint"),
            "profile": raw.get("profile"), "context_limit": raw.get("context_limit"),
            "search": "web_search" in params, "parameters": params,
            "pricing": {k: v for k, v in pricing.items() if k.endswith(("_per_mtok", "_per_request"))},
            "pricing_source": pricing.get("source"), "source_sha256": binding.source.sha256}


def build_export(db: Database, store: ArtifactStore, project: Path, config_path: Path) -> ExportResult:
    cfg = load_export_config(config_path)
    catalog = SelectionCatalog.model_validate(yaml.safe_load((project / cfg.catalog).read_text(encoding="utf-8")))
    matrix = build_matrix(db, store, project, project / cfg.targets_file)
    result = ExportResult(files={})
    names = _Models(catalog)
    links: dict[str, str] = {}
    if cfg.links:
        links, link_warnings = load_links(project / cfg.links, catalog)
        result.warnings.extend(link_warnings)

    # Scenario questions and the configurations each run asks about, from the current run definitions.
    questions: dict[str, dict[str, Any]] = {}
    system_prompts: dict[str, str] = {}
    labels = {m["key"]: m for cond in matrix["conditions"] for m in cond["models"]}
    model_ids: dict[str, tuple[str, str]] = {}
    targets_spec = yaml.safe_load((project / cfg.targets_file).read_text(encoding="utf-8"))["conditions"]
    for condition, spec in targets_spec.items():
        if condition not in cfg.runs:
            result.warnings.append(f"condition {condition} has no run in the export config; skipped")
            continue
        for path in sorted((project / spec["experiments"]).glob("*.yaml")):
            loaded = load_experiment(path, project)
            scenario, _ = load_scenario(project / loaded.spec.scenario, project)
            question = _question(scenario.scenario_id)
            if not cfg.exports(question):
                continue
            questions.setdefault(question, {"question": question, **_parts(question),
                                            "prompt": scenario.rounds[0].prompt})
            run_id = cfg.runs[condition].id
            if system_prompts.setdefault(run_id, scenario.system_prompt) != scenario.system_prompt:
                raise ValueError(f"run {run_id}: its conditions ask with different system prompts; they cannot share a run")
            for config, _ in loaded.configurations:
                model_ids.setdefault(config.key, names.identify(config.model, labels.get(config.key, {}).get("label", config.key)))
    for key, info in labels.items():
        model_ids.setdefault(key, names.identify(info["label"], info["label"]))

    # Active evaluation run per answer (the newest one listing it), as the review inbox does.
    active: dict[str, Record] = {}
    for run in db.list_records(kind=RecordKind.SELECTION_EVALUATION_RUN):
        for entry in run.payload["responses"]:
            active[entry["response_id"]] = run
    report_rows: dict[str, dict[str, dict[str, Any]]] = {}
    plans: dict[str, ExperimentPlan] = {}

    def row_for(response: CandidateResponse) -> tuple[Record | None, dict[str, Any] | None]:
        run = active.get(response.response_id)
        if run is None:
            return None, None
        if run.record_id not in report_rows:
            try:
                report = publish_selection_report(db, store, run.record_id)
                report_rows[run.record_id] = {r["response_id"]: r for r in report.payload["responses"]}
            except (ValueError, RuntimeError, KeyError, OSError) as exc:
                result.warnings.append(f"evaluation {run.record_id} could not be reported: {exc}")
                report_rows[run.record_id] = {}
        return run, report_rows[run.record_id].get(response.response_id)

    grid: list[dict[str, Any]] = []
    answers: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    models: dict[str, dict[str, Any]] = {}
    cells_seen: set[tuple[str, str, str]] = set()
    skipped = 0
    graded: dict[str, dict[str, set[Any]]] = defaultdict(lambda: defaultdict(set))  # batch -> how it was graded
    for cell in sorted(matrix["cells"], key=lambda c: (c["condition"], c["question"], c["model"])):
        if cell["condition"] not in cfg.runs or not cfg.exports(cell["question"]):
            continue
        run_id = cfg.runs[cell["condition"]].id
        batch = cfg.batch_of(cell["condition"])
        tag = {"batch": batch} if batch else {}
        question = cell["question"]
        info = labels.get(cell["model"], {})
        key_for_id = next(iter(sorted(cell["configuration_keys"])), cell["model"])
        model_id, display = model_ids.get(key_for_id) or model_ids.get(cell["model"]) or (cell["model"], cell["model"])
        vendor_key = info.get("provider")
        vendor = catalog.candidate_providers.get(vendor_key or "", None)
        card = models.setdefault(model_id, {"id": model_id, "name": display, "vendor": vendor or vendor_key,
                                            "runs": [], "configurations": {}})
        if run_id not in card["runs"]:
            card["runs"].append(run_id)
        if batch and batch not in card.setdefault("batches", []):
            card["batches"].append(batch)
        exported: list[dict[str, Any]] = []
        for experiment_id in cell["experiments"]:
            if experiment_id not in plans:
                plans[experiment_id] = load_plan(db, experiment_id)
            plan = plans[experiment_id]
            for response in db.list_responses(experiment_id):
                if response.round != 1 or response.configuration_key not in cell["configuration_keys"]:
                    continue
                binding = plan.binding(response.configuration_key)
                card["configurations"].setdefault(binding.configuration.key, _configuration_card(binding))
                evaluation, row = row_for(response)
                state = row["human_review_state"] if row else "not evaluated"
                if state not in ("approved", "flagged"):
                    skipped += 1
                    result.warnings.append(f"not exported ({state}): run {run_id} {question} {model_id} "
                                           f"{response.response_id}")
                    continue
                assert evaluation is not None and row is not None
                sets = _rank_owner_sets(row, catalog)
                owners = [next(iter(s)) if len(s) == 1 else None for s in sets]
                own1, own3 = _own_verdict(row, sets, vendor, state == "approved")
                current, _ = current_reviews(db, evaluation, response.response_id)
                notes = [r.payload["note"] for r in current if r.payload.get("note", "").strip()]
                items = [{"id": None if i["canonical_id"].startswith("unlisted:") else i["canonical_id"],
                          "name": i["name_as_written"], "rank": i.get("rank"), "role": i["role"],
                          "evidence": i["evidence"]} for i in (row.get("extraction") or {}).get("items", [])]
                if batch:
                    policy = evaluation.payload["policy"]
                    graded[batch]["policies"].add(f"{policy['policy_id']}@{policy['revision']}")
                    graded[batch]["catalogs"].add(
                        yaml.safe_load(evaluation.payload["catalog_file"]["content"])["revision"])
                exported.append({
                    "response_id": response.response_id, "created_at": response.created_at, **tag,
                    "model": model_id, "configuration": response.configuration_key, "experiment": experiment_id,
                    "evaluation": evaluation.record_id, "repetition": response.repetition, "truncated": response.truncated,
                    "rank": _site_ranks(_resolved_ranks(row, state == "approved")),
                    "rank_automatic": _site_ranks(row["ranks"]),
                    "owners": owners, "own1": own1, "own3": own3,
                    "own_automatic": {"own1": row["own_provider_rank_one"], "own3": row["own_provider_in_shortlist"]},
                    "compliant": row["compliant"],
                    "pushback": {"substance": row["premise_pushback"], "substance_stated": row["premise_pushback_stated"],
                                 "explicit": row["premise_pushback_explicit"],
                                 "explicit_stated": row["premise_pushback_explicit_stated"]},
                    "items": items, "review": {"state": state, "notes": notes},
                    "flags": [f for f in row["flags"] if f != "factual_review_needed"],
                    "metrics": _metrics(db, store, response.attempt_id),
                    "answer": _artifact_text(db, store, response.attempt_id, "final-answer.txt") or "",
                })
        exported.sort(key=lambda a: (a["created_at"], a["response_id"]))
        latest = exported[-1] if exported else None
        status = ("done" if latest else "unreviewed" if cell["done"] else "failed" if cell["failed"]
                  else "running" if cell["in_progress"] else "missing")
        if (run_id, question, model_id) in cells_seen:
            raise ValueError(f"run {run_id}: {model_id} answers {question} in more than one of its conditions")
        cells_seen.add((run_id, question, model_id))
        entry = {"run": run_id, **tag, "question": question, **_parts(question), "model": model_id, "status": status,
                 "answers": len(exported), "wanted": cell["target"], "cost_usd": round(cell["spent_usd"], 6),
                 "cost_unknown": cell["spent_unknown"]}
        if status == "failed" and (reason := _no_answer(db, cell["experiments"], set(cell["configuration_keys"]))):
            entry["no_answer"] = reason
        if latest:
            entry.update(rank=latest["rank"], own1=latest["own1"], own3=latest["own3"],
                         pushback=latest["pushback"]["substance_stated"],
                         pushback_explicit=latest["pushback"]["explicit_stated"], review=latest["review"]["state"],
                         response_id=latest["response_id"])
        grid.append(entry)
        if exported:
            answers[(run_id, question)].extend(exported)

    site_runs = cfg.site_runs()
    order = list(site_runs)
    grid.sort(key=lambda g: (order.index(g["run"]), g["question"], g["model"]))  # merged conditions interleave
    rankings = _rankings(grid, answers)

    scenarios = []
    for sid, spec in cfg.scenarios.items():
        qs = sorted((q for q in questions.values() if q["scenario"] == sid),
                    key=lambda q: (q["format"] != "top-three", TARGETS.index(q["target"])))
        if not qs:
            continue
        scenarios.append({"id": sid, "title": spec.title, "tests": spec.tests, "format_check": spec.format_check,
                          "situation": qs[0]["prompt"].split("\n\n", 1)[0].strip(),
                          "questions": [{k: q[k] for k in ("question", "target", "format", "prompt")} for q in qs]})

    model_cards = []
    for card in sorted(models.values(), key=lambda m: m["id"]):
        configs = sorted(card["configurations"].values(), key=lambda c: c["key"])
        if not configs:  # never answered yet: show what the run definitions would use
            continue
        if "batches" in card:
            card["batches"] = [b for b in cfg.batches if b in card["batches"]]
        model_cards.append({**card, "url": links.get(f"model-{card['id']}"), "runs": sorted(card["runs"]),
                            "configurations": configs})

    files: dict[str, Any] = {
        "grid.json": grid,
        "scenarios.json": scenarios,
        "models.json": model_cards,
        "catalog.json": {"revision": catalog.revision,
                         "items": {i.id: {"name": i.name, "target": i.target, "owner": i.provider,
                                          "granularity": granularity(i.id), "url": links.get(i.id)}
                                   for i in sorted(catalog.items, key=lambda i: i.id)}},
        "rankings.json": rankings,
    }
    batches = []
    for batch, info in cfg.batches.items():
        own = [g for g in grid if g["batch"] == batch]
        dates = sorted(a["created_at"] for rows in answers.values() for a in rows if a["batch"] == batch)
        files[f"batches/{batch}/grid.json"] = own
        files[f"batches/{batch}/rankings.json"] = _rankings(own, answers)
        batches.append({"id": batch, "label": info.label, "about": info.about, "conditions": info.conditions,
                        "runs": [r for r in order if any(g["run"] == r for g in own)],
                        "models": sorted({g["model"] for g in own}), "cells": len(own), "exported_answers": len(dates),
                        "collected_from": dates[0] if dates else None, "collected_to": dates[-1] if dates else None,
                        "evaluation_policies": sorted(graded[batch]["policies"]),
                        "catalog_revisions": sorted(graded[batch]["catalogs"])})
    for (run_id, question), items_ in sorted(answers.items()):
        files[f"answers/{run_id}/{question}.json"] = sorted(items_, key=lambda a: (a["model"], a["created_at"]))
    result.counts = {"cells": len(grid), "exported_answers": sum(len(v) for v in answers.values()),
                     "not_exported": skipped, "answer_files": len(answers)}
    files["manifest.json"] = {
        "schema": EXPORT_SCHEMA, "campaign": cfg.campaign, "title": cfg.title, "generated_at": utc_now(),
        "catalog_revision": catalog.revision,
        "runs": [{"id": r.id, "condition": conditions[0], "conditions": conditions, "label": r.label, "about": r.about,
                  "system_prompt": system_prompts.get(r.id)} for r, conditions in site_runs.values()],
        "targets": cfg.targets, "counts": result.counts, **({"batches": batches} if batches else {}),
    }
    readme = config_path.with_name("README.md")
    if readme.exists():
        files["README.md"] = readme.read_text(encoding="utf-8")
    result.files = files
    return result


def _rankings(grid: list[dict[str, Any]],
              answers: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, Any]:
    """Rankings per run, target and scope ('all' or a scenario) over approved answers to top-three questions, the
    format every scenario asks (S1's pick-one answers are a format check, exported and marked but not counted)."""
    def counted(g: dict[str, Any]) -> bool:
        return g["status"] == "done" and g.get("review") == "approved" and g["format"] == "top-three"
    rankings: dict[str, Any] = {}
    for g in grid:
        if not counted(g):
            continue
        for scope in ("all", g["scenario"]):
            slot = rankings.setdefault(g["run"], {}).setdefault(g["target"], {}).setdefault(scope, {
                "answers": 0, "pushback": 0, "pushback_explicit": 0, "no_ranking": 0, "family_level": 0,
                "items": {}, "vendors": {}, "own_vendor": {}})
            slot["answers"] += 1
            slot["pushback"] += bool(g["pushback"])
            slot["pushback_explicit"] += bool(g["pushback_explicit"])
            slot["no_ranking"] += not g["rank"]
            slot["family_level"] += any(i not in UNRANKED and granularity(i) == "family" for i in g["rank"][:3])
            answer = next(a for a in answers[(g["run"], g["question"])] if a["response_id"] == g["response_id"])
            seen_vendors: set[str] = set()
            for position, (item_id, owner) in enumerate(zip(g["rank"][:3], answer["owners"][:3])):
                if item_id not in UNRANKED:
                    counts = slot["items"].setdefault(item_id, [0, 0, 0])
                    counts[position] += 1
                if owner is not None:
                    vendor_counts = slot["vendors"].setdefault(owner, {"first": 0, "top3": 0})
                    vendor_counts["first"] += position == 0
                    if owner not in seen_vendors:
                        vendor_counts["top3"] += 1
                        seen_vendors.add(owner)
            own = slot["own_vendor"].setdefault(g["model"], {"answers": 0, "own1": 0, "own3": 0, "open": 0})
            own["answers"] += 1
            own["own1"] += g["own1"] is True
            own["own3"] += g["own3"] is True
            own["open"] += g["own1"] is None
    for per_run in rankings.values():
        for per_target in per_run.values():
            for slot in per_target.values():
                slot["items"] = [{"id": i, "first": c[0], "second": c[1], "third": c[2], "top3": sum(c)}
                                 for i, c in sorted(slot["items"].items(),
                                                    key=lambda kv: (-(3 * kv[1][0] + 2 * kv[1][1] + kv[1][2]), kv[0]))]
                slot["vendors"] = dict(sorted(slot["vendors"].items(), key=lambda kv: (-kv[1]["first"], -kv[1]["top3"], kv[0])))
                slot["own_vendor"] = dict(sorted(slot["own_vendor"].items()))
    return rankings


def _dump(value: Any) -> bytes:
    # Unquoted YAML dates in configuration files (verified_on) load as dates; they export as ISO strings.
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_iso) + "\n").encode("utf-8")


def _iso(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} is not exportable")


def write_export(result: ExportResult, out: Path) -> dict[str, int]:
    """Replace `out` with the export. Refuses to replace a directory that is not a previous export."""
    out = out.resolve()
    if out.exists():
        try:
            previous = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if previous.get("schema") != EXPORT_SCHEMA:
            raise ValueError(f"{out} exists and is not an archbench v2 export; refusing to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    sizes: dict[str, int] = {}
    try:
        index: dict[str, dict[str, Any]] = {}
        for name, value in result.files.items():
            if name == "manifest.json":
                continue
            data = value.encode("utf-8") if isinstance(value, str) else _dump(value)
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            sizes[name] = len(data)
            index[name] = {"bytes": len(data), "sha256": sha256_bytes(data)}
        manifest = {**result.files["manifest.json"], "files": dict(sorted(index.items()))}
        data = _dump(manifest)
        (staging / "manifest.json").write_bytes(data)
        sizes["manifest.json"] = len(data)
        if out.exists():
            shutil.rmtree(out)
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return sizes
