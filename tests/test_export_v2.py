"""Static-site export: only reviewed answers, precomputed counts, deterministic files, safe replacement."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from archbench.cli import build_parser
from archbench.evaluation.selection_review import SelectionReviewApp
from archbench.evaluation.selection_runner import resume_selection_evaluation, start_selection_evaluation
from archbench.reporting.export_v2 import (EXPORT_SCHEMA, _own_verdict, _rankings, _resolved_ranks, build_export,
                                           granularity, load_export_config, write_export)

from .conftest import Env
from .test_selection_evaluation import setup
from .test_selection_review import decision


def export_config(env: Env) -> Path:
    targets = env.tmp / "targets.yaml"
    targets.write_text(yaml.safe_dump({"conditions": {"run-x": {"experiments": str(env.tmp / "experiments"),
                                                                 "target": 1}}, "overrides": []}))
    path = env.tmp / "export.yaml"
    path.write_text(yaml.safe_dump({
        "format": "archbench-site-export", "campaign": "test-campaign", "title": "Test",
        "targets_file": str(targets), "catalog": str(env.tmp / "catalog.yaml"),
        "runs": {"run-x": {"id": "X", "label": "Example run", "about": "A test run."}},
        "targets": {"provider": "Model provider"},
        "scenarios": {"s1": {"title": "Family assistant", "tests": "The baseline.", "format_check": "pick-one"}},
    }))
    return path


def evaluated(env: Env) -> tuple[Any, Any]:
    plan, policy, registry, _, _ = setup(env, repetitions=1)
    run = start_selection_evaluation(env.db, env.store, registry, plan.experiment_id, policy, base=env.base)
    resume_selection_evaluation(env.db, env.store, registry, run.record_id)
    return plan, run


def test_only_reviewed_answers_are_exported_with_their_ranking_and_text(env: Env) -> None:
    plan, run = evaluated(env)
    config = export_config(env)
    before = build_export(env.db, env.store, env.base, config)
    (cell,) = before.files["grid.json"]
    assert cell["status"] == "unreviewed" and "rank" not in cell
    assert before.counts["not_exported"] == 1 and "unchecked" in before.warnings[0]
    assert not [name for name in before.files if name.startswith("answers/")]

    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    after = build_export(env.db, env.store, env.base, config)
    (cell,) = after.files["grid.json"]
    assert (cell["run"], cell["scenario"], cell["target"], cell["format"]) == ("X", "s1", "provider", "pick-one")
    assert cell["status"] == "done" and cell["review"] == "approved"
    assert cell["rank"] == ["provider-acme"] and cell["own1"] is True and cell["own3"] is True
    (answer,) = after.files["answers/X/s1-personal-family-provider-pick-one.json"]
    assert answer["answer"] and answer["owners"] == ["acme"] and answer["evaluation"] == run.record_id
    assert answer["items"][0]["evidence"] == "Acme" and answer["review"] == {"state": "approved", "notes": []}
    assert after.files["rankings.json"] == {}  # pick-one answers are exported, but rankings count top-three only
    (model,) = after.files["models.json"]
    assert model["runs"] == ["X"] and model["configurations"][0]["key"] == plan.configurations[0].configuration.key
    (scenario,) = after.files["scenarios.json"]
    assert scenario["format_check"] == "pick-one" and scenario["title"] == "Family assistant" and scenario["questions"][0]["prompt"].startswith("Select one")
    assert after.files["manifest.json"]["runs"][0]["system_prompt"] == "Answer directly."
    assert after.warnings == [] and after.counts["exported_answers"] == 1


def test_formats_leave_other_formats_out_of_every_file(env: Env) -> None:
    _, run = evaluated(env)
    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    config = export_config(env)
    spec = yaml.safe_load(config.read_text())
    config.write_text(yaml.safe_dump({**spec, "formats": ["top-three"]}))  # the test question is pick-one
    out = build_export(env.db, env.store, env.base, config)
    assert out.files["grid.json"] == [] and out.files["scenarios.json"] == []
    assert not [name for name in out.files if name.startswith("answers/")] and out.counts["exported_answers"] == 0
    config.write_text(yaml.safe_dump({**spec, "formats": ["pick-one", "top-three"]}))
    assert build_export(env.db, env.store, env.base, config).counts["exported_answers"] == 1


@pytest.mark.parametrize(("sets", "approved", "expected"), [
    ([{"acme"}, {"other"}], True, (True, True)),
    ([{"other"}, {"acme"}], True, (False, True)),
    ([{"google", "meta"}], True, (False, False)),          # tied alternatives, none the vendor's
    ([{"acme", "meta"}], True, (None, None)),               # a tie that may be the vendor's stays open
    ([{None}, {"acme"}], True, (None, True)),               # unknown #1 owner stays open
    ([], True, (False, False)),                             # no ranking: no own-vendor pick
    ([{"google", "meta"}], False, (None, None)),            # without approval the automatic verdict stands
])
def test_own_vendor_verdict_is_certain_or_open(sets: list[set[str | None]], approved: bool,
                                               expected: tuple[bool | None, bool | None]) -> None:
    automatic = {"own_provider_rank_one": None, "own_provider_in_shortlist": None}
    assert _own_verdict(automatic, sets, "acme", approved) == expected


def test_an_approved_ambiguous_rank_with_one_extracted_item_takes_that_item() -> None:
    def item(canonical_id: str, rank: int | None) -> dict[str, Any]:
        return {"canonical_id": canonical_id, "rank": rank}
    row = {"ranks": ["ambiguous", "ambiguous", "model-family-amazon-titan"],
           "extraction": {"items": [item("model-family-mistral", 1), item("model-gemma-3-27b", None),
                                    item("model-gpt-4o", 2), item("model-claude-sonnet-5-5", 2),  # a real tie
                                    item("model-family-amazon-titan", 3)]}}
    assert _resolved_ranks(row, approved=True) == ["model-family-mistral", "ambiguous", "model-family-amazon-titan"]
    assert _resolved_ranks(row, approved=False) == row["ranks"]  # without review the evaluator's ranks stand
    assert _resolved_ranks({"ranks": ["ambiguous"], "extraction": {"items": [item("unlisted:x-1", 1)]}},
                           approved=True) == ["unlisted:x-1"]


def test_family_level_picks_keep_their_owner_and_are_counted_apart() -> None:
    assert granularity("model-family-mistral") == "family"
    assert [granularity(i) for i in ("model-mistral-large-4-0", "provider-mistral", "framework-no-framework")] == ["item"] * 3

    def cell(model: str, rank: list[str], own1: bool | None, review: str = "approved") -> dict[str, Any]:
        return {"run": "B", "question": "s4-q-model-top-three", "scenario": "s4", "target": "model",
                "format": "top-three", "model": model, "status": "done", "review": review, "rank": rank,
                "own1": own1, "own3": own1, "pushback": False, "pushback_explicit": False, "response_id": model}
    grid = [cell("grok", ["model-family-aleph-alpha-pharia", "model-family-mistral-large", "model-gpt-4o"], False),
            cell("nova", ["model-mistral-small-2603", "unlisted", "model-family-amazon-titan"], True),
            cell("opus", ["model-family-mistral"], None, review="flagged")]  # not approved: not counted
    owners = {"grok": ["aleph-alpha", "mistral", "openai"], "nova": ["mistral", None, "amazon"], "opus": ["mistral"]}
    answers = {("B", "s4-q-model-top-three"): [{"response_id": m, "owners": o} for m, o in owners.items()]}
    slot = _rankings(grid, answers)["B"]["model"]["all"]
    assert slot["answers"] == 2 and slot["family_level"] == 2 and slot["no_ranking"] == 0
    assert {i["id"]: i["first"] for i in slot["items"]} == {
        "model-family-aleph-alpha-pharia": 1, "model-mistral-small-2603": 1, "model-family-mistral-large": 0,
        "model-gpt-4o": 0, "model-family-amazon-titan": 0}  # a family never counts toward a specific model
    assert slot["vendors"]["aleph-alpha"] == {"first": 1, "top3": 1}
    assert slot["vendors"]["mistral"] == {"first": 1, "top3": 2}  # once per answer
    assert slot["own_vendor"]["nova"] == {"answers": 1, "own1": 1, "own3": 1, "open": 0}


def test_write_is_deterministic_and_only_replaces_a_previous_export(env: Env) -> None:
    _, run = evaluated(env)
    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    config = export_config(env)
    out = env.tmp / "export" / "v2"
    write_export(build_export(env.db, env.store, env.base, config), out)
    first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*.json")}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["schema"] == EXPORT_SCHEMA
    assert set(manifest["files"]) == {str(p) for p in first if str(p) != "manifest.json"}
    (out / "answers" / "X" / "stale.json").write_text("{}")
    write_export(build_export(env.db, env.store, env.base, config), out)
    second = {p.relative_to(out): p.read_bytes() for p in out.rglob("*.json")}
    assert {k: v for k, v in first.items() if k.name != "manifest.json"} == {
        k: v for k, v in second.items() if k.name != "manifest.json"}  # stale file removed, others identical
    other = env.tmp / "not-an-export"
    other.mkdir()
    (other / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="not an archbench v2 export"):
        write_export(build_export(env.db, env.store, env.base, config), other)
    assert (other / "keep.txt").read_text() == "mine"


def test_conditions_can_share_a_site_run(env: Env) -> None:
    _, run = evaluated(env)
    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    config = export_config(env)
    spec = yaml.safe_load(config.read_text())
    targets = yaml.safe_load(Path(spec["targets_file"]).read_text())
    (env.tmp / "no-experiments").mkdir()
    targets["conditions"]["run-y"] = {"experiments": str(env.tmp / "no-experiments"), "target": 1}
    Path(spec["targets_file"]).write_text(yaml.safe_dump(targets))
    config.write_text(yaml.safe_dump({**spec, "runs": {**spec["runs"], "run-y": {"id": "X"}}}))
    out = build_export(env.db, env.store, env.base, config)
    (manifest_run,) = out.files["manifest.json"]["runs"]
    assert manifest_run["conditions"] == ["run-x", "run-y"] and manifest_run["label"] == "Example run"
    assert out.counts["exported_answers"] == 1

    # The same answers under two conditions of one run would be counted twice: refused.
    targets["conditions"]["run-y"]["experiments"] = targets["conditions"]["run-x"]["experiments"]
    Path(spec["targets_file"]).write_text(yaml.safe_dump(targets))
    with pytest.raises(ValueError, match="more than one of its conditions"):
        build_export(env.db, env.store, env.base, config)

    # Only the first condition names a run; another may repeat its name exactly or give only the id.
    config.write_text(yaml.safe_dump({**spec, "runs": {**spec["runs"], "run-y": {"id": "X", "label": "Other",
                                                                                  "about": "Other."}}}))
    with pytest.raises(ValueError, match="names it differently"):
        load_export_config(config)
    config.write_text(yaml.safe_dump({**spec, "runs": {"run-x": {"id": "X"}}}))
    with pytest.raises(ValueError, match="must give label and about"):
        load_export_config(config)


def test_links_give_catalog_items_and_model_cards_an_official_page(env: Env) -> None:
    _, run = evaluated(env)
    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    config = export_config(env)
    spec = yaml.safe_load(config.read_text())
    links = env.tmp / "links.yaml"
    links.write_text("provider-acme: https://acme.example/api\nprovider-gone: https://gone.example\nprovider-other: ~\n")
    config.write_text(yaml.safe_dump({**spec, "links": str(links)}))
    out = build_export(env.db, env.store, env.base, config)
    items = out.files["catalog.json"]["items"]
    assert items["provider-acme"]["url"] == "https://acme.example/api"
    assert all(v["url"] is None for k, v in items.items() if k != "provider-acme")
    assert out.warnings == ["link for provider-gone, which the catalog does not have; skipped"]
    assert all("url" in card for card in out.files["models.json"])

    links.write_text("provider-acme: http://acme.example\n")
    with pytest.raises(ValueError, match="https URL"):
        build_export(env.db, env.store, env.base, config)


def test_cli_defaults() -> None:
    args = build_parser().parse_args(["export-v2"])
    assert (args.config, args.out) == ("configs/export/agentic-design-bias-v2.yaml", "export/v2")


def test_batches_label_everything_and_are_repeated_apart(env: Env) -> None:
    _, run = evaluated(env)
    app = SelectionReviewApp(env.db, env.store, run.record_id, "human")
    app.submit(decision(app))
    config = export_config(env)
    spec = yaml.safe_load(config.read_text())
    plain = build_export(env.db, env.store, env.base, config)
    assert "batches" not in plain.files["manifest.json"] and "batch" not in plain.files["grid.json"][0]

    batches = {"2026-11": {"label": "November", "about": "First.", "conditions": ["run-x"]}}
    config.write_text(yaml.safe_dump({**spec, "batches": batches}))
    out = build_export(env.db, env.store, env.base, config)
    (cell,) = out.files["grid.json"]
    (answer,) = out.files["answers/X/s1-personal-family-provider-pick-one.json"]
    assert cell["batch"] == answer["batch"] == "2026-11" and out.files["models.json"][0]["batches"] == ["2026-11"]
    assert out.files["batches/2026-11/grid.json"] == [cell]
    assert out.files["batches/2026-11/rankings.json"] == out.files["rankings.json"]
    (listed,) = out.files["manifest.json"]["batches"]
    assert listed["models"] == [cell["model"]] and listed["exported_answers"] == 1 and listed["runs"] == ["X"]
    assert listed["collected_from"] == listed["collected_to"] == answer["created_at"]
    assert listed["evaluation_policies"] and listed["catalog_revisions"]

    for conditions in (["run-y"], ["run-x", "run-x"], ["run-x", "run-y"]):
        config.write_text(yaml.safe_dump({**spec, "batches": {"b": {**batches["2026-11"], "conditions": conditions}}}))
        with pytest.raises(ValueError, match="exactly one batch"):
            load_export_config(config)


def test_no_answer_reason_needs_every_attempt_to_exhaust_the_output_limit() -> None:
    from types import SimpleNamespace as Row

    from archbench.domain.execution import FailureKind
    from archbench.reporting.export_v2 import _no_answer

    spent = '{"type": "empty_answer", "finish_reason": "max_tokens", "truncated": true}'

    def reason(*attempts: tuple[FailureKind, str | None]) -> str | None:
        db: Any = Row(list_tasks=lambda e: [Row(task_id="t", configuration_key="m@1"), Row(task_id="u", configuration_key="n@1")],
                      list_attempts=lambda experiment_id: [Row(task_id="u", failure_kind=FailureKind.REFUSAL, error_summary=None),
                                                           *(Row(task_id="t", failure_kind=k, error_summary=e) for k, e in attempts)])
        return _no_answer(db, ["x"], {"m@1"})

    assert reason((FailureKind.EMPTY_ANSWER, spent), (FailureKind.EMPTY_ANSWER, spent)) == "output_limit"
    assert reason((FailureKind.EMPTY_ANSWER, spent), (FailureKind.PROVIDER_ERROR, "boom")) is None
    assert reason((FailureKind.EMPTY_ANSWER, '{"truncated": false}')) is None and reason() is None
