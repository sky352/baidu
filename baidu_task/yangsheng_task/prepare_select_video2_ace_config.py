#!/usr/bin/env python3
"""Create an ACE task config whose initial prompt is select_video2.py."""

import json
from pathlib import Path

from select_video2 import PROMPT_TEMPLATE


ROOT = Path(__file__).resolve().parent
BASE_CONFIG = ROOT.parent / "prompt_opt" / "configs" / "yangsheng_intent.json"
OUT_CONFIG = ROOT / "select_video2_ace_task.json"
OUT_PROMPT = ROOT / "select_video2_ace_prompt_template.txt"
OUT_RULES = ROOT / "select_video2_ace_initial_rules.txt"


def main() -> None:
    prompt = PROMPT_TEMPLATE.strip()
    rules_start = prompt.index("一级规则：")
    query_marker = "\n\nquery：{query}"
    query_start = prompt.index(query_marker)

    prompt_template = prompt[:rules_start] + "{rules_text}" + prompt[query_start:]
    initial_rules = prompt[rules_start:query_start].strip()

    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.pop("prompt_template", None)
    config.pop("default_rules_text", None)
    config["prompt_template_path"] = str(OUT_PROMPT)
    config["default_rules_text_path"] = str(OUT_RULES)
    runtime = config.setdefault("runtime_defaults", {})
    runtime["init_rule_paths"] = [str(OUT_RULES)]
    runtime["input"] = str(ROOT / "ace_hierarchical_split_v1" / "source_p1.json")
    runtime["out_dir"] = str(ROOT / "ace_run_select_video2_v1")

    OUT_PROMPT.write_text(prompt_template, encoding="utf-8")
    OUT_RULES.write_text(initial_rules + "\n", encoding="utf-8")
    OUT_CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"prompt_chars={len(prompt_template)}")
    print(f"rules_chars={len(initial_rules)}")
    print(f"config={OUT_CONFIG}")


if __name__ == "__main__":
    main()
