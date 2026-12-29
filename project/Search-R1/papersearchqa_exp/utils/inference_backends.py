#!/usr/bin/env python
"""Shared generation backends for PaperSearchQA experiments."""

from __future__ import annotations

from typing import Sequence


class GenerationBackend:
    def __init__(
        self,
        model_path: str,
        backend: str = "auto",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        seed: int = 42,
        max_model_len: int = 4096,
    ):
        self.backend = None
        self.tokenizer = None
        self.llm = None
        self.sampling_params_cls = None
        self.model = None
        self.torch = None
        self.seed = seed

        if backend in ("auto", "vllm"):
            try:
                from vllm import LLM, SamplingParams

                self.llm = LLM(
                    model=model_path,
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=gpu_memory_utilization,
                    trust_remote_code=True,
                    seed=seed,
                    max_model_len=max_model_len,
                )
                self.tokenizer = self.llm.get_tokenizer()
                self.sampling_params_cls = SamplingParams
                self.backend = "vllm"
                return
            except Exception:
                self.llm = None

        if backend in ("auto", "hf", "transformers", "vllm"):
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
                device_map="auto",
                trust_remote_code=True,
            )
            self.model.eval()
            self.torch = torch
            self.backend = "hf"
            return

        raise RuntimeError("Failed to initialize a generation backend.")

    def apply_chat_template(self, prompts: Sequence[str]) -> list[str]:
        if getattr(self.tokenizer, "chat_template", None):
            return [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for prompt in prompts
            ]
        return list(prompts)

    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int,
        temperature: float,
        stop: list[str] | None = None,
        batch_size: int | None = None,
    ) -> list[str]:
        if not prompts:
            return []

        if self.backend == "vllm":
            params = self.sampling_params_cls(
                max_tokens=max_new_tokens,
                temperature=max(temperature, 0.0),
                stop=stop,
                include_stop_str_in_output=True,
                seed=self.seed,
            )
            outputs = self.llm.generate(list(prompts), params)
            return [output.outputs[0].text for output in outputs]

        texts = []
        bs = batch_size or len(prompts)
        device = next(self.model.parameters()).device
        do_sample = temperature > 0
        for start in range(0, len(prompts), bs):
            batch_prompts = list(prompts[start:start + bs])
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=getattr(self.model.config, "max_position_embeddings", 4096),
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
            with self.torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=max(temperature, 1e-6),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            for row, prompt_len in zip(outputs, input_lengths):
                new_tokens = row[int(prompt_len):]
                decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                if stop:
                    stop_positions = []
                    for stop_str in stop:
                        pos = decoded.find(stop_str)
                        if pos != -1:
                            stop_positions.append(pos + len(stop_str))
                    if stop_positions:
                        decoded = decoded[:min(stop_positions)]
                texts.append(decoded)
        return texts
