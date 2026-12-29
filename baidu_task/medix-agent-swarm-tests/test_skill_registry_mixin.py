"""
SkillRegistryMixin 单元测试

医疗助手项目目录（.../medix-agent-swarm）为 root 只读，测试文件放在此处，
按文件路径加载被测模块。

运行：pytest /home/qianxiyu/task/medix-agent-swarm-tests -v

不依赖真实的 .claude/skills 目录，通过打桩 discover_skills 隔离验证
注册流程和参数推断逻辑。
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path("/home/qianxiyu/task/居丽叶简历项目7：医疗助手/medix-agent-swarm")


def _load_module(module_name: str, rel_path: str):
    """按文件路径加载模块并注册到 sys.modules（便于 monkeypatch 定位）"""
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    # 挂到父包上，monkeypatch.setattr("pkg.mod.attr", ...) 才能按点号路径解析
    parent_name, _, child_name = module_name.rpartition(".")
    if parent_name:
        setattr(sys.modules[parent_name], child_name, module)
    return module


# core/__init__.py 与 agents/__init__.py 会连带导入 llm_client -> openai/config，
# 这些是运行时依赖而非本用例关注点，因此用空壳包替代，只按需加载真正需要的模块
for _pkg in ("core", "agents"):
    _stub = types.ModuleType(_pkg)
    _stub.__path__ = [str(PROJECT_ROOT / _pkg)]
    sys.modules[_pkg] = _stub

SkillParameter = _load_module("core.skill_registry", "core/skill_registry.py").SkillParameter
_load_module("core.skill_loader", "core/skill_loader.py")
SkillRegistryMixin = _load_module(
    "agents.skill_registry_mixin", "agents/skill_registry_mixin.py"
).SkillRegistryMixin


class FakeRegistry:
    """记录 register 调用的假注册表"""

    def __init__(self):
        self.calls = []

    def register(self, name, function, description, parameters):
        self.calls.append({
            "name": name,
            "function": function,
            "description": description,
            "parameters": parameters,
        })


class DummyAgent(SkillRegistryMixin):
    def __init__(self):
        self.skill_registry = FakeRegistry()


def make_skill_info(name, function, metadata=None):
    """构造 discover_skills 返回的单条 skill 信息"""
    return {
        "name": name,
        "function_name": name.replace("-", "_"),
        "script_name": "script",
        "metadata": {} if metadata is None else metadata,
        "function": function,
    }


@pytest.fixture
def agent():
    return DummyAgent()


# ============================================================================
# register_all_skills
# ============================================================================

def test_register_all_skills_registers_every_discovered_skill(agent, monkeypatch):
    def search_knowledge(query: str):
        return query

    def assess_risk(symptoms: str, max_results: int = 5):
        return symptoms

    discovered = [
        make_skill_info("search-knowledge", search_knowledge, {"description": "查询医学知识库"}),
        make_skill_info("assess-risk", assess_risk, {"description": "评估症状风险"}),
    ]
    monkeypatch.setattr("agents.skill_registry_mixin.discover_skills", lambda root: discovered)

    agent.register_all_skills()

    calls = agent.skill_registry.calls
    assert [c["name"] for c in calls] == ["search_knowledge", "assess_risk"]
    assert [c["description"] for c in calls] == ["查询医学知识库", "评估症状风险"]
    assert [c["function"] for c in calls] == [search_knowledge, assess_risk]


def test_register_all_skills_falls_back_to_default_description(agent, monkeypatch):
    def no_meta_skill():
        pass

    discovered = [make_skill_info("no-meta-skill", no_meta_skill, metadata={})]
    monkeypatch.setattr("agents.skill_registry_mixin.discover_skills", lambda root: discovered)

    agent.register_all_skills()

    assert agent.skill_registry.calls[0]["description"] == "Skill: no-meta-skill"


def test_register_all_skills_with_no_skills_registers_nothing(agent, monkeypatch):
    monkeypatch.setattr("agents.skill_registry_mixin.discover_skills", lambda root: [])

    agent.register_all_skills()

    assert agent.skill_registry.calls == []


def test_register_all_skills_scans_project_root(agent, monkeypatch):
    seen = {}

    def fake_discover(root):
        seen["root"] = root
        return []

    monkeypatch.setattr("agents.skill_registry_mixin.discover_skills", fake_discover)

    agent.register_all_skills()

    # mixin 位于 agents/ 目录下，扫描目标应为项目根目录
    assert seen["root"] == PROJECT_ROOT


def test_register_all_skills_passes_inferred_parameters(agent, monkeypatch):
    def diagnose(symptoms: str, max_iterations: int = 3):
        pass

    discovered = [make_skill_info("diagnose", diagnose, {"description": "诊断"})]
    monkeypatch.setattr("agents.skill_registry_mixin.discover_skills", lambda root: discovered)

    agent.register_all_skills()

    params = agent.skill_registry.calls[0]["parameters"]
    assert [(p.name, p.type, p.required) for p in params] == [
        ("symptoms", "string", True),
        ("max_iterations", "number", False),
    ]


# ============================================================================
# _infer_skill_parameters
# ============================================================================

def test_infer_parameters_returns_skill_parameter_instances(agent):
    def skill(query: str):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert len(params) == 1
    assert isinstance(params[0], SkillParameter)


def test_infer_parameters_marks_defaults_as_optional(agent):
    def skill(required_arg, optional_arg="default", none_arg=None):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert [(p.name, p.required) for p in params] == [
        ("required_arg", True),
        ("optional_arg", False),
        ("none_arg", False),
    ]


def test_infer_parameters_skips_self_args_kwargs(agent):
    def skill(self, query, args, kwargs):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert [p.name for p in params] == ["query"]


def test_infer_parameters_skips_varargs_by_name(agent):
    def skill(query, *args, **kwargs):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert [p.name for p in params] == ["query"]


@pytest.mark.parametrize(
    "param_name",
    ["count", "result_count", "limit", "max_results", "max", "iterations", "max_iterations"],
)
def test_infer_parameters_detects_number_type(agent, param_name):
    namespace = {}
    exec(f"def skill({param_name}=1): pass", namespace)

    params = agent._infer_skill_parameters(make_skill_info("skill", namespace["skill"]))

    assert params[0].type == "number"


@pytest.mark.parametrize("param_name", ["query", "symptoms", "disease_name", "user_id"])
def test_infer_parameters_defaults_to_string_type(agent, param_name):
    namespace = {}
    exec(f"def skill({param_name}=None): pass", namespace)

    params = agent._infer_skill_parameters(make_skill_info("skill", namespace["skill"]))

    assert params[0].type == "string"


def test_infer_parameters_keyword_match_is_substring_based(agent):
    """已知行为：关键字是子串匹配，counting_mode 这类名字会被误判为 number"""
    def skill(counting_mode="off"):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert params[0].type == "number"


def test_infer_parameters_humanizes_description(agent):
    def skill(disease_name: str, icd_code: str = ""):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert [p.description for p in params] == ["Disease Name", "Icd Code"]


def test_infer_parameters_for_no_arg_function(agent):
    def skill():
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert params == []


def test_infer_parameters_supports_async_skill(agent):
    async def skill(query: str, limit: int = 10):
        pass

    params = agent._infer_skill_parameters(make_skill_info("skill", skill))

    assert [(p.name, p.type) for p in params] == [("query", "string"), ("limit", "number")]
