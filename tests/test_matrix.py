"""Campaign progress: exact inputs, Google route aggregation, targets, and spend."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from archbench.execution.controller import Controller
from archbench.reporting.matrix import Spend, build_matrix, render_html

from .conftest import Env


def targets(env: Env, target: int, overrides: list[dict[str, object]] | None = None) -> Path:
    path = env.tmp / "targets.yaml"
    path.write_text(yaml.safe_dump({"conditions": {"run-x": {"experiments": str(env.tmp / "experiments"),
                                                              "target": target}},
                                    "overrides": overrides or []}))
    return path


def test_cells_count_answers_with_the_current_bytes_and_apply_targets(env: Env) -> None:
    alpha, beta = env.config("alpha"), env.config("beta")
    plan = env.plan(env.experiment("exp-m", [alpha, beta], repetitions=2))
    Controller(env.db, env.store, env.registry).run(plan)
    path = targets(env, 3, [{"condition": "run-x", "model": "beta@1", "target": 1}])
    data = build_matrix(env.db, env.store, env.base, path)
    cells = {c["model"]: c for c in data["cells"]}
    assert (cells["alpha@1"]["done"], cells["alpha@1"]["target"]) == (2, 3)  # round-1 answers only
    assert (cells["beta@1"]["done"], cells["beta@1"]["target"]) == (2, 1)
    assert cells["alpha@1"]["experiments"] == ["exp-m"]
    summary = data["summary"]["run-x"]
    assert (summary["answers"], summary["target"], summary["failed"]) == (4, 4, 0)
    assert summary["spent_usd"] == 0 and summary["spent_unknown"] == 0  # the fake adapter bills nothing
    page = render_html(data)
    assert "2/3" in page and "2/1" in page and "run-x" in page

    # Changing a configuration's bytes starts its cell from zero: old answers no longer count.
    alpha.write_text(alpha.read_text() + "# revised\n")
    data = build_matrix(env.db, env.store, env.base, path)
    cells = {c["model"]: c for c in data["cells"]}
    assert cells["alpha@1"]["done"] == 0 and cells["beta@1"]["done"] == 2


def test_failed_tasks_are_counted_separately(env: Env) -> None:
    flaky = env.config("flaky", adapter_options={"permanent_failure_rounds": [1]})
    plan = env.plan(env.experiment("exp-f", [flaky], repetitions=1))
    Controller(env.db, env.store, env.registry).run(plan)
    data = build_matrix(env.db, env.store, env.base, targets(env, 1))
    (cell,) = data["cells"]
    assert (cell["done"], cell["failed"], cell["attempts"]) == (0, 1, 1)


def test_google_routes_share_one_column_and_target_without_double_counting(env: Env,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    studio = env.config("google-studio", provider="google", model="google/gemini-example-1",
                        adapter_options={"provider_endpoint": "google-ai-studio", "pricing": {"rate": 1}})
    vertex = env.config("google-vertex", provider="google", model="google/gemini-example-1",
                        adapter_options={"provider_endpoint": "google-vertex/global", "pricing": {"rate": 2},
                                         "timeout_s": 900})
    changed_data = yaml.safe_load(vertex.read_text())
    changed_data["parameters"]["seed"] = {"state": "explicit", "value": 77}
    changed = env.config("google-other-settings", **{k: v for k, v in changed_data.items()
                                                    if k != "configuration_id"})
    older = env.config("google-other-version", provider="google", model="google/gemini-example-0")
    studio_exp = env.experiment("exp-studio", [studio], repetitions=1)
    vertex_exp = env.experiment("exp-vertex", [vertex], repetitions=1)
    history_exp = env.experiment("exp-history", [vertex, changed, older], repetitions=1)
    for path in (studio_exp, vertex_exp, history_exp):
        Controller(env.db, env.store, env.registry).run(env.plan(path))
    history_exp.unlink()  # frozen history remains; these variants are not current campaign requirements
    monkeypatch.setattr("archbench.reporting.matrix._attempt_cost", lambda *args: Spend(usd=1))
    monkeypatch.setattr("archbench.reporting.matrix._evaluation_spend", lambda *args: Spend(usd=7))
    path = targets(env, 1, [{"condition": "run-x", "model": "google-vertex@1", "target": 4}])
    data = build_matrix(env.db, env.store, env.base, path)
    (column,) = data["conditions"][0]["models"]
    assert column["key"] == "google/gemini-example-1"
    assert len(data["conditions"][0]["questions"]) == 1
    (cell,) = data["cells"]
    assert (cell["done"], cell["target"], cell["attempts"]) == (3, 4, 3)
    assert cell["configuration_keys"] == ["google-studio@1", "google-vertex@1"]
    summary = data["summary"]["run-x"]
    assert (summary["answers"], summary["target"], summary["spent_usd"], summary["evaluation_usd"]) == (3, 4, 3, 21)
    assert render_html(data).count("<span>gemini-example-1</span>") == 1
    studio_exp.unlink()  # changing the selected route must still count the AI Studio answer
    assert build_matrix(env.db, env.store, env.base, path)["cells"][0]["done"] == 3
    current = yaml.safe_load(vertex.read_text())
    current["parameters"]["max_output_tokens"]["value"] += 1
    vertex.write_text(yaml.safe_dump(current))
    assert build_matrix(env.db, env.store, env.base, path)["cells"][0]["done"] == 0
    current["model"] = "google/gemini-example-2"
    vertex.write_text(yaml.safe_dump(current))
    assert build_matrix(env.db, env.store, env.base, path)["cells"][0]["done"] == 0
