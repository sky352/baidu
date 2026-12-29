import torch
import re
from collections import defaultdict
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np
from .tensor_helper import TensorHelper, TensorConfig
from verl import DataProto
from verl.utils.tracking import Tracking
from verl.utils.reward_score.qa_cost_aware import em_check, f1_score
import shutil
import requests

@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int 
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    no_think_rl: bool=False
    search_url: str = None
    topk: int = 3
    online_realized_gain: bool = False
    realized_gain_gamma: float = 1.0
    probe_max_new_tokens: int = 128


ANSWER_PROBE_SUFFIX = (
    "\nYou must stop searching now. Based only on the information currently available, "
    "give the best concise answer inside <answer> and </answer>. Do not use <search>.\n"
)

SEARCH_SPAN_PATTERN = re.compile(r"<search>.*?</search>", re.DOTALL)
THINK_SPAN_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
ANSWER_SPAN_PATTERN = re.compile(r"<answer>.*?</answer>", re.DOTALL)
INFORMATION_SPAN_PATTERN = re.compile(r"<information>.*?</information>", re.DOTALL)

class LLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length
        ))

    def _extract_answer(self, text: str) -> str:
        matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
        if matches:
            return matches[-1].strip()
        return ""

    def _score_answer(self, answer: str, golden_answers: Any) -> float:
        if not answer:
            return 0.0
        if isinstance(golden_answers, dict):
            golden_answers = golden_answers.get('target', [])
        if hasattr(golden_answers, "tolist"):
            golden_answers = golden_answers.tolist()
        if isinstance(golden_answers, str):
            golden_answers = [golden_answers]
        return 1.0 if em_check(answer, golden_answers) else float(f1_score(answer, golden_answers))

    def _append_text_to_rollings(self, rollings: DataProto, text: str) -> DataProto:
        batch_size = rollings.batch['input_ids'].shape[0]
        suffix_ids = self.tokenizer(
            [text] * batch_size,
            add_special_tokens=False,
            return_tensors='pt',
            padding='longest',
        )['input_ids'].to(rollings.batch['input_ids'].device)

        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            suffix_ids,
        ])
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        probe_batch = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:],
        })
        probe_batch.meta_info.update(dict(rollings.meta_info))
        return probe_batch

    def _run_answer_probe(
        self,
        rollings: DataProto,
        probe_mask: torch.Tensor,
        ground_truth_targets: List[Any],
    ) -> Dict[int, float]:
        if probe_mask.sum().item() == 0:
            return {}

        probe_rollings = DataProto.from_dict(
            {
                k: v[probe_mask].clone()
                for k, v in rollings.batch.items()
            },
            meta_info=dict(rollings.meta_info),
        )
        probe_rollings = self._append_text_to_rollings(probe_rollings, ANSWER_PROBE_SUFFIX)
        probe_rollings.meta_info['recompute_log_prob'] = False
        probe_rollings.meta_info['rollout_kwargs'] = {
            'temperature': 0.0,
            'top_p': 1.0,
            'top_k': -1,
            'n': 1,
            'max_tokens': self.config.probe_max_new_tokens,
            'stop': ['</answer>'],
        }

        probe_output = self._generate_with_gpu_padding(probe_rollings)
        probe_texts = self.tokenizer.batch_decode(
            probe_output.batch['responses'],
            skip_special_tokens=True,
        )
        probe_scores: Dict[int, float] = {}
        probe_indices = torch.nonzero(probe_mask, as_tuple=False).squeeze(-1).tolist()
        for local_idx, global_idx in enumerate(probe_indices):
            answer = self._extract_answer(probe_texts[local_idx])
            probe_scores[global_idx] = self._score_answer(answer, ground_truth_targets[global_idx])
        return probe_scores

    def _bellman_backup(self, gains: List[float]) -> List[float]:
        running = 0.0
        backups = [0.0] * len(gains)
        for idx in range(len(gains) - 1, -1, -1):
            running = float(gains[idx]) + self.config.realized_gain_gamma * max(running, 0.0)
            backups[idx] = running
        return backups

    def _build_online_reward_metadata(self, step_records: List[List[Dict[str, Any]]]) -> Dict[str, np.ndarray]:
        token_positions = []
        realized_gains = []
        backup_values = []
        probe_scores = []
        search_queries = []
        for records in step_records:
            gains = [float(item['delta']) for item in records]
            backups = self._bellman_backup(gains) if gains else []
            token_positions.append([int(item['token_pos']) for item in records])
            realized_gains.append(gains)
            backup_values.append(backups)
            probe_scores.append([float(item['probe_score']) for item in records])
            search_queries.append([item['query'] for item in records])
        return {
            'online_search_token_positions': np.array(token_positions, dtype=object),
            'online_realized_gains': np.array(realized_gains, dtype=object),
            'online_backup_values': np.array(backup_values, dtype=object),
            'online_probe_scores': np.array(probe_scores, dtype=object),
            'online_search_queries': np.array(search_queries, dtype=object),
        }

    @staticmethod
    def _extract_text_spans(pattern: re.Pattern, text: str) -> List[Tuple[int, int]]:
        return [(match.start(), match.end()) for match in pattern.finditer(text or "")]

    def _char_spans_to_token_spans(
        self,
        text: str,
        valid_len: int,
        char_spans: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        if not text or valid_len <= 0 or not char_spans:
            return []
        try:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoded.get("offset_mapping") or []
        except Exception:
            offsets = []
        if not offsets:
            return []

        max_len = min(valid_len, len(offsets))
        token_spans: List[Tuple[int, int]] = []
        for char_start, char_end in char_spans:
            token_ids = [
                idx
                for idx, (tok_start, tok_end) in enumerate(offsets[:max_len])
                if tok_end > tok_start and not (tok_end <= char_start or tok_start >= char_end)
            ]
            if token_ids:
                token_spans.append((token_ids[0], token_ids[-1] + 1))
        return token_spans

    def _build_response_masks(
        self,
        responses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        batch_size, response_length = responses.shape
        process_mask = torch.zeros_like(responses, dtype=torch.bool)
        outcome_mask = torch.zeros_like(responses, dtype=torch.bool)
        optimization_mask = torch.zeros_like(responses, dtype=torch.bool)
        process_spans: List[List[Tuple[int, int]]] = []

        for row_idx in range(batch_size):
            valid_len = int((responses[row_idx] != self.tokenizer.pad_token_id).sum().item())
            # Some code paths can preserve response buffers as floating tensors even
            # though token ids are semantically integral. Normalize before decode so
            # tokenizer backends never see floats.
            response_ids = responses[row_idx, :valid_len].to(dtype=torch.long)
            response_text = self.tokenizer.decode(
                response_ids.tolist(),
                skip_special_tokens=True,
            )

            search_token_spans = self._char_spans_to_token_spans(
                response_text,
                valid_len,
                self._extract_text_spans(SEARCH_SPAN_PATTERN, response_text),
            )
            think_token_spans = self._char_spans_to_token_spans(
                response_text,
                valid_len,
                self._extract_text_spans(THINK_SPAN_PATTERN, response_text),
            )
            answer_token_spans = self._char_spans_to_token_spans(
                response_text,
                valid_len,
                self._extract_text_spans(ANSWER_SPAN_PATTERN, response_text),
            )
            info_token_spans = self._char_spans_to_token_spans(
                response_text,
                valid_len,
                self._extract_text_spans(INFORMATION_SPAN_PATTERN, response_text),
            )

            for start, end in search_token_spans:
                process_mask[row_idx, start:end] = True
            if think_token_spans:
                selected_outcome_spans = think_token_spans + answer_token_spans
            else:
                selected_outcome_spans = [(0, valid_len)]
            for start, end in selected_outcome_spans:
                outcome_mask[row_idx, start:end] = True
            for start, end in search_token_spans + info_token_spans:
                outcome_mask[row_idx, start:end] = False

            optimization_mask[row_idx] = process_mask[row_idx] | outcome_mask[row_idx]
            process_spans.append(search_token_spans)

        return (
            process_mask,
            outcome_mask,
            optimization_mask,
            np.array(process_spans, dtype=object),
        )

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest"
        )['input_ids']

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        """Process responses to stop at search operation or answer operation."""
        responses_str = self.tokenizer.batch_decode(
            responses, 
            skip_special_tokens=True
        )

        responses_str = [resp.split('</search>')[0] + '</search>'
                 if '</search>' in resp 
                 else resp.split('</answer>')[0] + '</answer>'
                 if '</answer>' in resp 
                 else resp
                 for resp in responses_str]

        if self.config.no_think_rl:
            raise ValueError('stop')
            # if no_think_rl is enabled, only keep action in the str
            actions, _ = self.env.postprocess_predictions(responses_str)
            responses_str=[f"<answer>{envs[idx].ACTION_LOOKUP[action]}</answer>" for idx, action in enumerate(actions)]
            print("RESPONSES:", responses_str)
        responses = self._batch_tokenize(responses_str)
        return responses, responses_str

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Process next observations from environment."""
        
        next_obs_ids = self.tokenizer(
            next_obs, 
            padding='longest',
            return_tensors='pt',
            add_special_tokens=False,  # Prevents adding special tokens
        )['input_ids']

        if next_obs_ids.shape[1] > self.config.max_obs_length:
            print(f"[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, {next_obs_ids.shape[1]} & {self.config.max_obs_length}")            
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]

        return next_obs_ids

    def _update_rolling_state(self, rollings: DataProto, cur_responses: torch.Tensor, 
                            next_obs_ids: torch.Tensor) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            cur_responses,
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })
        new_rollings.meta_info.update(rollings.meta_info)
        
        return new_rollings

    def _info_masked_concatenate_with_padding(self, 
                prompt: torch.Tensor, 
                prompt_with_mask: torch.Tensor, 
                response: torch.Tensor, 
                info: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=info.dtype, device=info.device) # information mask
            tensors_with_mask.append(info_mask)
        
        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info

    def _update_right_side(self, right_side: Dict, 
                          cur_responses: torch.Tensor,
                          next_obs_ids: torch.Tensor = None) -> Dict:
        """Update right side state."""
        if next_obs_ids != None:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    next_obs_ids, 
                    pad_to_left=False
                )
        else:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    pad_to_left=False
                )
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)
        
        return {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len]}

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by num_gpus, pad with first sequence
            then remove padding from output
        """
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)
            
        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        
        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)
        
        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch, meta_info=dict(active_batch.meta_info))
        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        return padded_output

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor, rollout_context: DataProto = None) -> Tuple[Dict, Dict]:
        """Run main LLM generation loop."""
        
        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:]}
        original_right_side = {'responses': initial_input_ids[:, []], 'responses_with_info_mask': initial_input_ids[:, []]}
        
        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool)
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        valid_search_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        active_num_list = [active_mask.sum().item()]
        rollings = gen_batch
        ground_truth_targets = None
        prev_probe_scores = [0.0 for _ in range(gen_batch.batch['input_ids'].shape[0])]
        online_step_records: List[List[Dict[str, Any]]] = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]
        if self.config.online_realized_gain and rollout_context is not None:
            reward_models = rollout_context.non_tensor_batch.get('reward_model')
            if reward_models is not None:
                ground_truth_targets = [item['ground_truth']['target'] for item in reward_models]

        # Main generation loop
        for step in range(self.config.max_turns):
            if not active_mask.sum():
                break
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )
            
            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # Execute in environment and process observations
            next_obs, dones, valid_action, is_search = self.execute_predictions(
                responses_str, self.tokenizer.pad_token, active_mask
            )
            
            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            turns_stats[curr_active_mask] += 1
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)

            next_obs_ids = self._process_next_obs(next_obs)

            pre_response_lengths = (original_right_side['responses'] != self.tokenizer.pad_token_id).sum(dim=1)
            response_lengths = (responses_ids != self.tokenizer.pad_token_id).sum(dim=1)
            
            # Update states
            rollings = self._update_rolling_state(
                rollings,
                responses_ids,
                next_obs_ids
            )
            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
                next_obs_ids
            )

            if self.config.online_realized_gain and ground_truth_targets is not None:
                search_mask = torch.tensor([bool(x) for x in is_search], dtype=torch.bool)
                if search_mask.any():
                    probe_scores = self._run_answer_probe(rollings, search_mask, ground_truth_targets)
                    for idx, probe_score in probe_scores.items():
                        delta = float(probe_score - prev_probe_scores[idx])
                        prev_probe_scores[idx] = float(probe_score)
                        token_pos = int(pre_response_lengths[idx].item() + response_lengths[idx].item() - 1)
                        online_step_records[idx].append(
                            {
                                'token_pos': token_pos,
                                'delta': delta,
                                'probe_score': float(probe_score),
                                'query': contents[idx],
                            }
                        )
            
        # final LLM rollout
        if active_mask.sum():
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # # Execute in environment and process observations
            _, dones, valid_action, is_search = self.execute_predictions(
                responses_str, self.tokenizer.pad_token, active_mask, do_search=False
            )

            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)
            

            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
            )
        
        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_search_stats.tolist()
        
        print("ACTIVE_TRAJ_NUM:", active_num_list)
        
        reward_metadata = self._build_online_reward_metadata(online_step_records) if self.config.online_realized_gain else None
        return self._compose_final_output(original_left_side, original_right_side, meta_info, reward_metadata)

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict,
                            reward_metadata: Dict[str, np.ndarray] | None = None) -> Tuple[Dict, Dict]:
        """Compose final generation output."""
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']
        
        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )

        process_mask, outcome_mask, optimization_mask, process_spans = self._build_response_masks(
            final_output['responses']
        )
        final_output['process_mask'] = process_mask.long()
        final_output['outcome_mask'] = outcome_mask.long()
        final_output['optimization_mask'] = optimization_mask.long()

        if reward_metadata is None:
            reward_metadata = {}
        reward_metadata['online_process_token_spans'] = process_spans
        
        final_output = DataProto.from_dict(final_output, non_tensors=reward_metadata)
        final_output.meta_info.update(meta_info)
        
        return final_output

    def execute_predictions(self, predictions: List[str], pad_token: str, active_mask=None, do_search=True) -> List[str]:
        """
        Execute predictions across multiple environments.
        NOTE: the function is the actual `step` function in the environment
        NOTE penalty_for_invalid is not included in observation shown to the LLM
        
        Args:
            envs: List of environment instances
            predictions: List of action predictions
            pad_token: Token to use for padding
            
        Returns:
            List of observation strings
        """
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []
        
        search_queries = [content for action, content in zip(cur_actions, contents) if action == 'search']
        if do_search:
            search_results = self.batch_search(search_queries)
            assert len(search_results) == sum([1 for action in cur_actions if action == 'search'])
        else:
            search_results = [''] * sum([1 for action in cur_actions if action == 'search'])

        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
            else:
                if action == 'answer':
                    next_obs.append('')
                    dones.append(1)
                    valid_action.append(1)
                    is_search.append(0)
                elif action == 'search':
                    next_obs.append(f'\n\n<information>{search_results.pop(0).strip()}</information>\n\n')
                    dones.append(0)
                    valid_action.append(1)
                    is_search.append(1)
                else:
                    next_obs.append(f'\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n')
                    dones.append(0)
                    valid_action.append(0)
                    is_search.append(0)
            
        assert len(search_results) == 0
            
        return next_obs, dones, valid_action, is_search

    def postprocess_predictions(self, predictions: List[Any]) -> Tuple[List[int], List[bool]]:
        """
        Process (text-based) predictions from llm into actions and validity flags.
        
        Args:
            predictions: List of raw predictions
            
        Returns:
            Tuple of (actions list, validity flags list)
        """
        actions = []
        contents = []
                
        for prediction in predictions:
            if isinstance(prediction, str): # for llm output
                pattern = r'<(search|answer)>(.*?)</\1>'
                match = re.search(pattern, prediction, re.DOTALL)
                if match:
                    content = match.group(2).strip()  # Return only the content inside the tags
                    action = match.group(1)
                else:
                    content = ''
                    action = None
            else:
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            
            actions.append(action)
            contents.append(content)
            
        return actions, contents

    def batch_search(self, queries: List[str] = None) -> str:
        """
        Batchified search for queries.
        Args:
            queries: queries to call the search engine
        Returns:
            search results which is concatenated into a string
        """
        results = self._batch_search(queries)['result']
        
        return [self._passages2string(result) for result in results]

    def _batch_search(self, queries):
        
        payload = {
            "queries": queries,
            "topk": self.config.topk,
            "return_scores": True
        }
        
        return requests.post(self.config.search_url, json=payload).json()

    def _passages2string(self, retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
            
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference
