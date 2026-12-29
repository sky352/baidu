from __future__ import annotations

from types import SimpleNamespace
import uuid

import pytest

from agents.ml_agent.evocoder.evaluator import (
    EDAEvaluator,
    EnsembleEvaluator,
    EvoCoderEvaluatorConfig,
    GetSplitterEvaluator,
    LoadDataEvaluator,
    PreprocessEvaluator,
    TrainAndPredictEvaluator,
    WorkflowEvaluator,
)
from agents.ml_agent.evocoder.stage_context_provider import (
    PreprocessContextProvider,
    TaskConfig,
    WorkflowContextProvider,
)
from agents.ml_agent.planner.ml_planner import MLPlannerAgent
from agents.ml_agent.ml_evolve_agent import MLAgent
from agents.ml_agent.utils import system
from agents.ml_agent.utils import utils
from agents.ml_agent.utils.solutions import simplify_solution
from loongflow.agentsdk.message import Message
from loongflow.framework.pes.context import Context


SOURCE_HASH = "sha256:" + "a" * 64
POLICY_HASH = "sha256:" + "b" * 64


@pytest.mark.parametrize(
    "evaluator_type",
    [
        EDAEvaluator,
        LoadDataEvaluator,
        GetSplitterEvaluator,
        PreprocessEvaluator,
        TrainAndPredictEvaluator,
        EnsembleEvaluator,
        WorkflowEvaluator,
    ],
)
def test_generated_evaluator_code_compiles_with_selector_contract(
    evaluator_type,
    tmp_path,
):
    evaluator = evaluator_type(
        EvoCoderEvaluatorConfig(
            workspace_path=str(tmp_path),
            task_data_path="/tmp/task-data",
            selector_enabled=True,
            selector_source_hash=SOURCE_HASH,
            selector_policy_hash=POLICY_HASH,
        )
    )

    generated = evaluator._get_evaluate_code()

    compile(generated, f"<{evaluator_type.__name__}>", "exec")
    assert "/tmp/task-data" in generated
    assert SOURCE_HASH in generated
    assert POLICY_HASH in generated


def _task_config() -> TaskConfig:
    return TaskConfig(
        task_description="binary classification",
        task_data_path="/tmp/task",
        workspace_path="/tmp/output",
        selector_enabled=True,
        selector_source_hash=SOURCE_HASH,
        selector_policy_hash=POLICY_HASH,
        code_deps={
            "load_data": "def load_data(): pass",
            "get_splitter": "def get_splitter(): pass",
            "preprocess": "def preprocess(): pass",
            "train_and_predict": "PREDICTION_ENGINES = {}",
            "ensemble": "def ensemble(): pass",
        },
    )


def test_preprocess_prompt_requires_fixed_selector_and_getters():
    messages = PreprocessContextProvider().provide(_task_config())
    prompt = "\n".join(str(message.content[0].data) for message in messages)

    assert "FrozenFeatureSelector" in prompt
    assert "selector.fit(X_train_features)" in prompt
    assert "get_selector_manifest" in prompt
    assert "get_feature_manifest" in prompt
    assert SOURCE_HASH in prompt
    assert POLICY_HASH in prompt


def test_workflow_prompt_requires_fold_and_final_manifest_artifacts():
    messages = WorkflowContextProvider().provide(_task_config())
    prompt = "\n".join(str(message.content[0].data) for message in messages)

    assert "selector_manifests" in prompt
    assert "feature_manifests" in prompt
    assert "final_refit" in prompt
    assert "selector_manifest_path" in prompt
    assert "feature_manifest_path" in prompt


def test_solution_simplifier_accepts_single_mapping():
    @simplify_solution
    def memory_status():
        return {"solution_id": "one", "score": 0.5, "ignored": True}

    assert memory_status() == [{"solution_id": "one", "score": 0.5}]


def test_planner_recovers_plan_from_unexecuted_tool_call():
    expected = {
        "load_data": "load",
        "get_splitter": "split",
        "preprocess": "features",
        "train_and_predict": "train",
        "ensemble": "blend",
        "workflow": "run",
    }
    message = Message.from_tool_call(
        target="submit_plan",
        arguments={"plan": expected},
    )

    assert MLPlannerAgent._extract_plan_payload(message) == expected


def test_ml_runner_promotes_configured_stage_data_path(monkeypatch, tmp_path):
    task_root = tmp_path / "task"
    public_dir = task_root / "public"
    public_dir.mkdir(parents=True)
    (public_dir / "description.md").write_text("task", encoding="utf-8")
    monkeypatch.setattr(
        system,
        "get_hardware_context",
        lambda: {"hardware_info": "cpu", "gpu_available": False, "gpu_count": 0},
    )
    monkeypatch.setattr(
        system,
        "get_directory_structure",
        lambda path: f"structure:{path}",
    )
    config = {
        "evolve": {
            "metadata": {
                "stage_task_data_path": str(task_root),
                "optimization_constraints": "Use MEG and Search only.",
            },
        }
    }

    merged = MLAgent()._merge_custom_configs(
        SimpleNamespace(task_data_path=str(public_dir)),
        config,
    )

    assert merged["evolve"]["metadata"]["task_data_path"] == str(task_root)
    assert merged["evolve"]["metadata"]["task_dir_structure"] == (
        f"structure:{task_root}"
    )
    assert "Use MEG and Search only." in merged["evolve"]["task"]


def test_planner_can_seed_fresh_workspace_from_explicit_eda_cache(tmp_path):
    info_path = tmp_path / "cached_eda.txt"
    code_path = tmp_path / "cached_eda.py"
    info_path.write_text("## EDA REPORT START ##\nreport\n## EDA REPORT END ##")
    code_path.write_text("def eda(): return 'report'\n")
    context = Context(
        base_path=str(tmp_path / "output"),
        task="task",
        task_id=uuid.uuid4(),
        island_id=0,
        current_iteration=1,
        metadata={
            "eda_cache_info_path": str(info_path),
            "eda_cache_code_path": str(code_path),
        },
    )

    MLPlannerAgent._seed_eda_cache(context)

    assert utils.get_latest_eda_info(context).startswith("## EDA REPORT START")
    assert utils.get_latest_eda_code(context).startswith("def eda")
