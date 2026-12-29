#!/usr/bin/env python3
from importlib.util import find_spec
from pathlib import Path


PATCH_SNIPPET = """        # Important so temperature scaling/logit tweaking affects the TIS log probs
        logprobs_mode="processed_logprobs",
        disable_custom_all_reduce=os.environ.get(
            "VLLM_DISABLE_CUSTOM_ALL_REDUCE", "1"
        ).lower() in ("1", "true", "yes", "on"),
    )"""

TARGET_SNIPPET = """        # Important so temperature scaling/logit tweaking affects the TIS log probs
        logprobs_mode="processed_logprobs",
    )"""


def main() -> None:
    spec = find_spec("trl.scripts.vllm_serve")
    if spec is None or spec.origin is None:
        raise SystemExit("Could not locate trl.scripts.vllm_serve")

    path = Path(spec.origin)
    text = path.read_text(encoding="utf-8")

    if "disable_custom_all_reduce=os.environ.get(" in text:
        print(f"[patch] already patched: {path}")
        return

    if TARGET_SNIPPET not in text:
        raise SystemExit(f"[patch] target snippet not found in {path}")

    path.write_text(text.replace(TARGET_SNIPPET, PATCH_SNIPPET, 1), encoding="utf-8")
    print(f"[patch] patched: {path}")


if __name__ == "__main__":
    main()
