"""
Modified main_ppo for scientific search with cost-aware reward.

Extends the original Search-R1 main_ppo.py with:
1. Support for scientific QA data sources (bioasq, pubmedqa, papersearchqa)
2. Process Reward Model integration
3. Cost-aware reward with adaptive Lagrangian multiplier
4. F1 scoring in addition to EM

Usage:
    Same as original train_grpo.sh / train_ppo.sh but with:
    - data_source set to 'bioasq' / 'pubmedqa' / 'papersearchqa'
    - additional env vars:
        SEARCH_R1_PRM_PATH: path to trained PRM checkpoint
        SEARCH_R1_ALPHA: process reward weight (default 0.3)
        SEARCH_R1_COST_BUDGET: cost budget for adaptive lambda (default 4.0)
"""

from verl import DataProto
import torch
import re
import os
import json
import numpy as np
from difflib import SequenceMatcher

from verl.utils.reward_score import qa_em
from verl.utils.reward_score.qa_cost_aware import (
    compute_score_cost_aware,
    extract_answer,
    count_search_steps,
)
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


VALUE_SEARCH_PATTERN = re.compile(
    r"<search>\s*(.*?)\s*</search>\s*<information>\s*(.*?)\s*</information>",
    re.DOTALL,
)


def normalize_oracle_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_question_from_prompt(prompt_str: str) -> str:
    if "Question:" in prompt_str:
        return prompt_str.rsplit("Question:", 1)[-1].strip()
    return ""


def extract_search_steps_from_response(response_str: str) -> list[dict]:
    steps = []
    for match in VALUE_SEARCH_PATTERN.finditer(response_str):
        steps.append(
            {
                "action": "search",
                "search_query": match.group(1).strip(),
                "search_results_formatted": match.group(2).strip(),
            }
        )
    return steps


class ValueHeadScorer:
    """Load a trained Value Head and score executed search actions in a trajectory."""

    def __init__(
        self,
        model_path: str,
        base_model_path: str,
        device: str,
        use_lora: bool = True,
        batch_size: int = 4,
        max_length: int = 1024,
    ):
        from transformers import AutoTokenizer
        from papersearchqa_exp.data.build_value_head_dataset import format_state_text
        from papersearchqa_exp.models.value_aware_model import ValueAwareModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.format_state_text = format_state_text
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = ValueAwareModel(
            base_model_path,
            dropout=0.1,
            gradient_checkpointing=False,
            use_lora=use_lora,
        ).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[ValueHeadScorer] Missing keys ignored: {missing}")
        if unexpected:
            print(f"[ValueHeadScorer] Unexpected keys ignored: {unexpected}")
        self.model.eval()

    @staticmethod
    def _extract_question(prompt_str: str) -> str:
        return extract_question_from_prompt(prompt_str)

    @staticmethod
    def _extract_steps(response_str: str) -> list[dict]:
        return extract_search_steps_from_response(response_str)

    @torch.no_grad()
    def score_response(self, prompt_str: str, response_str: str) -> list[float]:
        question = self._extract_question(prompt_str)
        steps = self._extract_steps(response_str)
        if not question or not steps:
            return []

        inputs = [self.format_state_text(question, steps, idx) for idx in range(len(steps))]
        preds: list[float] = []
        for start in range(0, len(inputs), self.batch_size):
            batch_text = inputs[start:start + self.batch_size]
            enc = self.tokenizer(
                batch_text,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            value_pred, _, _ = self.model(enc["input_ids"], enc["attention_mask"])
            preds.extend(float(v) for v in value_pred.detach().cpu().tolist())
        return preds


class OracleContinueValueScorer:
    """Lookup offline counterfactual continue-values for executed search steps."""

    def __init__(
        self,
        counterfactual_path: str,
        value_field: str = "backup_value",
        fallback_mode: str = "order_mean",
        fuzzy_query_threshold: float = 0.90,
    ):
        self.counterfactual_path = counterfactual_path
        self.value_field = value_field
        self.fallback_mode = fallback_mode
        self.fuzzy_query_threshold = fuzzy_query_threshold
        self.exact_index: dict[tuple[str, int, str], float] = {}
        self.by_question_order: dict[tuple[str, int], list[tuple[str, float]]] = {}
        self.order_means: dict[tuple[str, int], float] = {}
        self.stats = {
            "calls": 0,
            "steps": 0,
            "exact_hits": 0,
            "fuzzy_hits": 0,
            "fallback_hits": 0,
            "misses": 0,
        }

        with open(counterfactual_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                question = normalize_oracle_text(row.get("question", ""))
                search_order = int(row.get("search_order", 0))
                query = normalize_oracle_text(row.get("search_query", ""))
                value = row.get(value_field)
                if value is None:
                    value = row.get("continue_value", 0.0)
                value = float(value or 0.0)
                self.exact_index[(question, search_order, query)] = value
                self.by_question_order.setdefault((question, search_order), []).append((query, value))

        for key, items in self.by_question_order.items():
            self.order_means[key] = float(sum(value for _, value in items) / max(len(items), 1))

        print(
            "[OracleContinueValueScorer] loaded "
            f"{len(self.exact_index)} oracle nodes from {counterfactual_path} "
            f"(value_field={value_field}, fallback={fallback_mode}, fuzzy_threshold={fuzzy_query_threshold})"
        )

    def _lookup_value(self, question: str, search_order: int, query: str) -> tuple[float, str]:
        question_key = normalize_oracle_text(question)
        query_key = normalize_oracle_text(query)
        exact_key = (question_key, search_order, query_key)
        if exact_key in self.exact_index:
            return self.exact_index[exact_key], "exact"

        bucket = self.by_question_order.get((question_key, search_order), [])
        if bucket and self.fuzzy_query_threshold > 0:
            best_query = ""
            best_score = -1.0
            best_value = 0.0
            for candidate_query, candidate_value in bucket:
                score = SequenceMatcher(None, query_key, candidate_query).ratio()
                if score > best_score:
                    best_score = score
                    best_query = candidate_query
                    best_value = candidate_value
            if best_score >= self.fuzzy_query_threshold:
                return best_value, "fuzzy"

        if bucket and self.fallback_mode == "order_mean":
            return self.order_means[(question_key, search_order)], "fallback"
        return 0.0, "miss"

    def score_response(self, prompt_str: str, response_str: str) -> list[float]:
        question = extract_question_from_prompt(prompt_str)
        steps = extract_search_steps_from_response(response_str)
        if not question or not steps:
            return []

        scores: list[float] = []
        self.stats["calls"] += 1
        for search_order, step in enumerate(steps):
            value, match_type = self._lookup_value(question, search_order, step.get("search_query", ""))
            scores.append(float(value))
            self.stats["steps"] += 1
            if match_type == "exact":
                self.stats["exact_hits"] += 1
            elif match_type == "fuzzy":
                self.stats["fuzzy_hits"] += 1
            elif match_type == "fallback":
                self.stats["fallback_hits"] += 1
            else:
                self.stats["misses"] += 1

        if self.stats["calls"] % 128 == 0:
            print(
                "[OracleContinueValueScorer] "
                f"calls={self.stats['calls']} steps={self.stats['steps']} "
                f"exact={self.stats['exact_hits']} fuzzy={self.stats['fuzzy_hits']} "
                f"fallback={self.stats['fallback_hits']} misses={self.stats['misses']}"
            )
        return scores


def _select_rm_score_fn(data_source):
    """Extended to support scientific search data sources."""
    open_domain_sources = ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']
    scientific_sources = ['bioasq', 'pubmedqa', 'papersearchqa']

    if data_source in open_domain_sources:
        return qa_em.compute_score_em
    elif data_source in scientific_sources:
        return None  # handled by CostAwareRewardManager
    else:
        raise NotImplementedError(f"Unknown data source: {data_source}")


class CostAwareRewardManager:
    """Reward manager with PRM integration and cost-aware optimization."""

    def __init__(
        self,
        tokenizer,
        num_examine=0,
        format_score=0.0,
        prm_model=None,
        prm_tokenizer=None,
        value_head_scorer=None,
        value_reward_eta=0.0,
        oracle_value_scorer=None,
        oracle_value_eta=0.0,
        online_gain_eta=0.0,
        alpha=0.3,
        lambda_init=0.1,
        lambda_lr=0.01,
        cost_budget=4.0,
        w_search=0.1,
        w_docs=0.05,
        w_tokens=0.001,
    ):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.format_score = format_score

        # PRM
        self.prm_model = prm_model
        self.prm_tokenizer = prm_tokenizer
        self.value_head_scorer = value_head_scorer
        self.value_reward_eta = value_reward_eta
        self.oracle_value_scorer = oracle_value_scorer
        self.oracle_value_eta = oracle_value_eta
        self.online_gain_eta = online_gain_eta

        # Cost-aware params
        self.alpha = alpha
        self.lambda_cost = lambda_init
        self.lambda_lr = lambda_lr
        self.cost_budget = cost_budget
        self.w_search = w_search
        self.w_docs = w_docs
        self.w_tokens = w_tokens

        # Tracking
        self.batch_costs = []
        self.batch_count = 0

    def _get_prm_scores(self, solution_str):
        """Get PRM scores for each search step in the trajectory."""
        if self.prm_model is None:
            return []

        # Extract search step positions and build prefixes
        search_pattern = r'(<search>.*?</search>\s*<information>.*?</information>)'
        matches = list(re.finditer(search_pattern, solution_str, re.DOTALL))
        if not matches:
            return []

        scores = []
        from search_r1.prm.dataset import format_prm_input

        for match in matches:
            prefix_text = solution_str[:match.end()]

            encoding = self.prm_tokenizer(
                prefix_text,
                truncation=True,
                max_length=2048,
                return_tensors="pt",
            )
            device = next(self.prm_model.parameters()).device
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)

            with torch.no_grad():
                result = self.prm_model.predict(input_ids, attention_mask)
                scores.append(result["pred_score"][0].item())

        return scores

    def _update_lambda(self):
        """Update Lagrangian multiplier based on batch cost statistics."""
        if not self.batch_costs:
            return

        avg_cost = np.mean(self.batch_costs)
        self.lambda_cost = max(0.0, self.lambda_cost + self.lambda_lr * (avg_cost - self.cost_budget))
        self.batch_costs = []
        self.batch_count += 1

        if self.batch_count % 10 == 0:
            print(f"[Lambda Update] lambda={self.lambda_cost:.4f} avg_cost={avg_cost:.3f} budget={self.cost_budget}")

    def __call__(self, data: DataProto):
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        outcome_scores = torch.zeros(len(data), dtype=torch.float32)

        already_print_data_sources = {}
        batch_costs_local = []

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            data_source = data_item.non_tensor_batch['data_source']

            # For open-domain sources, use original EM scoring
            open_domain = ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']
            if data_source in open_domain:
                score = qa_em.compute_score_em(
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    format_score=self.format_score,
                )
            else:
                # Scientific search: use cost-aware scoring
                prm_scores = self._get_prm_scores(sequences_str)

                score, breakdown = compute_score_cost_aware(
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    prm_scores=prm_scores,
                    alpha=self.alpha,
                    lambda_cost=self.lambda_cost,
                    w_search=self.w_search,
                    w_docs=self.w_docs,
                    w_tokens=self.w_tokens,
                    format_score=self.format_score,
                    tokenizer=self.tokenizer,
                )
                if self.value_head_scorer is not None and self.value_reward_eta != 0.0:
                    value_scores = self.value_head_scorer.score_response(prompt_str, response_str)
                    value_reward = float(sum(value_scores)) if value_scores else 0.0
                    score += self.value_reward_eta * value_reward
                    breakdown["value_reward_raw"] = value_reward
                    breakdown["value_reward_scaled"] = self.value_reward_eta * value_reward
                if self.oracle_value_scorer is not None and self.oracle_value_eta != 0.0:
                    oracle_scores = self.oracle_value_scorer.score_response(prompt_str, response_str)
                    oracle_reward = float(sum(oracle_scores)) if oracle_scores else 0.0
                    score += self.oracle_value_eta * oracle_reward
                    breakdown["oracle_value_reward_raw"] = oracle_reward
                    breakdown["oracle_value_reward_scaled"] = self.oracle_value_eta * oracle_reward
                batch_costs_local.append(breakdown["cost"])

            reward_tensor[i, valid_response_length - 1] = score
            outcome_scores[i] = float(score)

            if self.online_gain_eta != 0.0:
                step_positions = data_item.non_tensor_batch.get('online_search_token_positions', [])
                backup_values = data_item.non_tensor_batch.get('online_backup_values', [])
                online_reward = 0.0
                for pos, val in zip(step_positions, backup_values):
                    pos = int(pos)
                    val = float(val)
                    if 0 <= pos < valid_response_length:
                        reward_tensor[i, pos] += self.online_gain_eta * val
                        online_reward += val
                if online_reward != 0.0:
                    print(
                        f"[OnlineGain] reward_raw={online_reward:.3f} "
                        f"reward_scaled={self.online_gain_eta * online_reward:.3f} "
                        f"steps={len(backup_values)}"
                    )

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        # Update adaptive lambda
        self.batch_costs.extend(batch_costs_local)
        if len(self.batch_costs) >= 64:
            self._update_lambda()

        data.batch['outcome_scores'] = outcome_scores
        return reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        ray_num_cpus = int(os.environ.get('SEARCH_R1_RAY_NUM_CPUS', str(min(os.cpu_count() or 1, 8))))
        ray.init(
            runtime_env={
                'env_vars': {
                    'TOKENIZERS_PARALLELISM': os.environ.get('TOKENIZERS_PARALLELISM', 'true'),
                    'NCCL_DEBUG': os.environ.get('NCCL_DEBUG', 'WARN'),
                    'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', '1'),
                    'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS', '1'),
                    'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS', '1'),
                    'NUMEXPR_NUM_THREADS': os.environ.get('NUMEXPR_NUM_THREADS', '1'),
                }
            },
            include_dashboard=False,
            num_cpus=ray_num_cpus,
        )
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer
    from pprint import pprint
    from omegaconf import OmegaConf

    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # --- PRM loading ---
    prm_model = None
    prm_tokenizer = None
    prm_path = os.environ.get("SEARCH_R1_PRM_PATH", "")
    if prm_path and os.path.exists(prm_path):
        print(f"Loading PRM from {prm_path}...")
        from search_r1.prm.model import ProcessRewardModel
        backbone_path = os.environ.get("SEARCH_R1_PRM_BACKBONE", local_path)
        prm_model = ProcessRewardModel(model_path=backbone_path)
        state_dict = torch.load(os.path.join(prm_path, "model.pt"), map_location="cpu")
        prm_model.load_state_dict(state_dict)
        prm_model = prm_model.to("cuda").eval()
        for param in prm_model.parameters():
            param.requires_grad = False
        prm_tokenizer = AutoTokenizer.from_pretrained(backbone_path, trust_remote_code=True)
        print("PRM loaded successfully.")
    else:
        print("No PRM path set. Running without process reward.")

    # --- Value Head shaping loading ---
    value_head_scorer = None
    value_reward_eta = float(os.environ.get("SEARCH_R1_VALUE_REWARD_ETA", "0.0"))
    value_head_path = os.environ.get("SEARCH_R1_VALUE_HEAD_PATH", "")
    if value_head_path and os.path.exists(value_head_path) and value_reward_eta != 0.0:
        value_head_base = os.environ.get("SEARCH_R1_VALUE_HEAD_BASE", local_path)
        value_head_device = os.environ.get(
            "SEARCH_R1_VALUE_HEAD_DEVICE",
            "cuda:0" if torch.cuda.is_available() else "cpu",
        )
        value_head_use_lora = os.environ.get("SEARCH_R1_VALUE_HEAD_USE_LORA", "1") != "0"
        value_head_batch_size = int(os.environ.get("SEARCH_R1_VALUE_HEAD_BATCH_SIZE", "4"))
        value_head_max_length = int(os.environ.get("SEARCH_R1_VALUE_HEAD_MAX_LENGTH", "1024"))
        print(
            f"Loading Value Head from {value_head_path} "
            f"(eta={value_reward_eta}, device={value_head_device})..."
        )
        value_head_scorer = ValueHeadScorer(
            model_path=value_head_path,
            base_model_path=value_head_base,
            device=value_head_device,
            use_lora=value_head_use_lora,
            batch_size=value_head_batch_size,
            max_length=value_head_max_length,
        )
        print("Value Head shaping loaded successfully.")
    else:
        print("No Value Head shaping configured. Running without Value Head reward.")

    # --- Oracle continue-value shaping loading ---
    oracle_value_scorer = None
    oracle_value_eta = float(os.environ.get("SEARCH_R1_ORACLE_VALUE_ETA", "0.0"))
    oracle_value_path = os.environ.get("SEARCH_R1_ORACLE_VALUE_PATH", "")
    if oracle_value_path and os.path.exists(oracle_value_path) and oracle_value_eta != 0.0:
        oracle_value_field = os.environ.get("SEARCH_R1_ORACLE_VALUE_FIELD", "backup_value")
        oracle_fallback_mode = os.environ.get("SEARCH_R1_ORACLE_VALUE_FALLBACK", "order_mean")
        oracle_fuzzy_threshold = float(os.environ.get("SEARCH_R1_ORACLE_QUERY_FUZZY_THRESHOLD", "0.90"))
        print(
            f"Loading Oracle continue-value from {oracle_value_path} "
            f"(eta={oracle_value_eta}, field={oracle_value_field}, "
            f"fallback={oracle_fallback_mode}, fuzzy={oracle_fuzzy_threshold})..."
        )
        oracle_value_scorer = OracleContinueValueScorer(
            counterfactual_path=oracle_value_path,
            value_field=oracle_value_field,
            fallback_mode=oracle_fallback_mode,
            fuzzy_query_threshold=oracle_fuzzy_threshold,
        )
        print("Oracle continue-value shaping loaded successfully.")
    else:
        print("No oracle continue-value shaping configured. Running without oracle shaping.")

    # --- Cost-aware params ---
    alpha = float(os.environ.get("SEARCH_R1_ALPHA", "0.3"))
    lambda_init = float(os.environ.get("SEARCH_R1_LAMBDA_INIT", "0.1"))
    lambda_lr = float(os.environ.get("SEARCH_R1_LAMBDA_LR", "0.01"))
    cost_budget = float(os.environ.get("SEARCH_R1_COST_BUDGET", "4.0"))
    online_gain_eta = float(os.environ.get("SEARCH_R1_ONLINE_GAIN_ETA", "0.0"))
    online_gain_gamma = float(os.environ.get("SEARCH_R1_ONLINE_GAIN_GAMMA", "1.0"))
    probe_max_tokens = int(os.environ.get("SEARCH_R1_PROBE_MAX_TOKENS", "128"))

    # --- Worker setup ---
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup
    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup
    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = CostAwareRewardManager(
        tokenizer=tokenizer,
        num_examine=0,
        prm_model=prm_model,
        prm_tokenizer=prm_tokenizer,
        value_head_scorer=value_head_scorer,
        value_reward_eta=value_reward_eta,
        oracle_value_scorer=oracle_value_scorer,
        oracle_value_eta=oracle_value_eta,
        online_gain_eta=online_gain_eta,
        alpha=alpha,
        lambda_init=lambda_init,
        lambda_lr=lambda_lr,
        cost_budget=cost_budget,
    )

    val_reward_fn = CostAwareRewardManager(
        tokenizer=tokenizer,
        num_examine=1,
        prm_model=prm_model,
        prm_tokenizer=prm_tokenizer,
        value_head_scorer=None,
        value_reward_eta=0.0,
        oracle_value_scorer=None,
        oracle_value_eta=0.0,
        online_gain_eta=0.0,
        alpha=0.0,       # validation: only outcome reward
        lambda_init=0.0,  # no cost penalty for validation
    )

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
