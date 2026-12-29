# Finance Temporal Conversion Data Selection

This directory builds fixed, auditable P1/P2 datasets for user-level stock-advisor and
investor-education conversion classification. The model input preserves event timing; the label is not
ordinary stock-investment intent.

## Layout

- `build_finance_p1_master.py`: streams raw Parquet and builds the complete label-map-v1 securities pool.
- `select_finance_p1_coreset.py`: exact-conflict audit, proxy label-consistency audit, local BGE embeddings, semantic clustering, and boundary selection.
- `build_finance_p2_contrast_pairs.py`: builds diverse, nearest cross-label pairs from P2-dev only for autonomous rule induction.
- `validate_finance_p1_outputs.py`: validates counts, opt/dev isolation, audit reasons, quotas, and embeddings.
- `restore_finance_p2_from_predictions.py`: restores the exact historical P2 query/gold input without reusing predictions.
- `configs/finance_p1_selection.json`: reproducible paths and selection parameters.
- `configs/finance_ace_bge_selected.json`: isolated ACE experiment paths and runtime settings.
- `configs/finance_ace_bge_selected_p2_dev.json`: ACE variant that selects candidates on a fixed P2-dev split.
- `run_finance_p1_selection.sh`: end-to-end data generation.
- `run_finance_p2_temporal.sh`: rebuilds P2 from raw events and creates isolated P2-dev/P2-holdout splits.
- `../data_selection_out/finance_p1_v2_temporal_bge/`: generated P1 data, embedding cache, audits, and manifest.

## Method

1. Keep events in `query_level_2 in {证券业, 证劵业}` from the latest seven days.
2. Keep the latest 15 actual events, including repeated searches, and order them from oldest to newest.
3. Render each event with its distance from the observation point, gap from the previous event, and
   seven-day exact-query frequency. This exposes bursts, persistence, and session boundaries to the model.
4. Remove same-label exact duplicates and isolate exact temporal sequences with conflicting labels.
5. Split users into opt/dev before fitting any label-aware selector.
6. Use five-fold out-of-fold TF-IDF logistic regression to flag the bottom 5% label-consistency examples per class for audit. These are not asserted label errors.
7. Embed only the clean optimization pool with local `BAAI/bge-large-zh-v1.5` using CLS pooling and L2 normalization.
8. Keep all clean opt positives and select negatives at 1:5:
   - 40% semantic-cluster representatives;
   - 30% nearest cross-label boundary examples;
   - 20% reliable negatives containing conversion-like language or deceptively strong temporal activity;
   - 10% behavior-category long-tail coverage.
9. Build a fixed dev set at a 10.7% positive rate. Dev users never participate in proxy scoring or coreset selection.

## Run

```bash
cd /ssd3/qianxiyu/task/prompt_opt
CUDA_VISIBLE_DEVICES=0 bash data_selection/run_finance_p1_selection.sh
```

The extraction script uses the existing `vllm` environment for `pyarrow`. The selector uses the existing
`myenv` environment for CUDA, Transformers, Sentence Transformers, and scikit-learn. No package installation
is required.

## Outputs

- `p1_opt_selected.jsonl`: samples visible to the prompt reflector/curator.
- `p1_dev_fixed.jsonl`: fixed candidate-selection dev set.
- `audit_exact_label_conflicts.jsonl`: identical normalized sequences carrying both labels.
- `audit_same_label_duplicates.jsonl`: exact redundant records removed from selection.
- `audit_proxy_label_suspects.jsonl`: low out-of-fold consistency records for human review.
- `p1_selection_manifest.json`: counts, parameters, quotas, and provenance.
- `p1_validation_report.json`: machine-checked isolation, ratio, audit, and embedding results.
- `bge_embeddings.float16.npy`: reusable normalized embedding cache.
- `bge_embedding_manifest.json`: model, pooling, shape, and row-key mapping.

## Automated FN Review Mining

`mine_p1_business_fn_review.py` builds a human-review queue for business-label
false negatives without touching V1. It extracts P1 users with raw business
label `1`, runs a specified baseline prompt, retains only prediction `0`, then
round-robins across behavior type, query-count bucket, and active-day bucket.
It deduplicates both the full temporal sequence and the Query sequence visible
to annotators.

The checked-in runnable entry is:

```bash
cd /ssd3/qianxiyu/task/prompt_opt
bash data/p1_business_fn_review_v1/run.sh
```

Its output CSV is `data/p1_business_fn_review_v1/annotator_fn_review_400.csv`.
It contains source business labels and baseline predictions as evidence only;
the four blank human columns are the sole fields to be filled by annotation.
For a different target size, invoke the final `select` step with `--target N`.

## ACE Validation

Use the fixed opt and dev files separately. `--evaluate-baseline-holdout` forces a same-parent P2 A/B instead
of comparing against historical metrics from a different rules file.

```bash
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python \
  agent_loop/ace_prompt_experiment.py \
  --task-config configs/finance_stock_intent.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --source-input data_selection_out/finance_p1_v2_temporal_bge/p1_opt_selected.jsonl \
  --dev-input data_selection_out/finance_p2_v3_temporal_validation/p2_dev_seed42.jsonl \
  --holdout-input data_selection_out/finance_p2_v3_temporal_validation/p2_holdout_seed42.jsonl \
  --init-rules rules/finance_advisor_conversion_baseline.txt \
  --out-dir finance_ace_temporal_p2dev_out \
  --rounds 3 \
  --num-candidates 3 \
  --max-candidate-attempts 2 \
  --min-rule-length-ratio 0.55 \
  --max-rule-length-ratio 1.35 \
  --batch-size 512 \
  --tp-size 2 \
  --enforce-eager \
  --evaluate-baseline-holdout
```

Keep the same initial rules, model settings, candidate count, seed, and holdout for any comparison with
another P1 selection method.

Each round generates three directed candidates from the current parent. The Reflector receives balanced
FP/FN examples from both P1-opt and the configured dev split, with provenance attached. Candidates are
compared with the parent only on the configured dev split and accepted only after a strict weighted-score
improvement. P2-holdout remains isolated until final reporting. An accepted rule refreshes both P1-opt and
dev errors before the next round.

Candidate rules are complete free-text rewrites. They may add, remove, rename, merge, split, or reorder any
section. The only content-shape gate is total length: 0.55 to 1.35 times the current parent rules.

## Autonomous ACE Validation

The autonomous mode removes the hand-authored task description, initial finance rules, candidate goals,
keyword trigger tags, precision/recall weights, and holdout acceptance thresholds. It induces the initial
rules from a deterministic label-balanced P1 sample. Later candidates receive only the current rules,
labeled errors, metrics, and prior candidate outcomes. Different candidates use different error slices and
sampling temperatures. The minimal JSON schemas remain as the program/LLM communication protocol.

Candidate selection uses only P2-dev binary F1. P2-holdout is still isolated until the selected rule is
finalized.

```bash
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python \
  agent_loop/ace_prompt_experiment.py \
  --autonomous \
  --task-config configs/finance_stock_intent_autonomous.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --source-input data_selection_out/finance_p1_v2_temporal_bge/p1_opt_selected.jsonl \
  --dev-input data_selection_out/finance_p2_v3_temporal_validation/p2_dev_seed42.jsonl \
  --holdout-input data_selection_out/finance_p2_v3_temporal_validation/p2_holdout_seed42.jsonl \
  --out-dir finance_ace_autonomous_p2dev_out \
  --rounds 3 \
  --num-candidates 3 \
  --max-candidate-attempts 2 \
  --min-rule-length-ratio 0.55 \
  --max-rule-length-ratio 1.35 \
  --batch-size 512 \
  --tp-size 2 \
  --enforce-eager \
  --evaluate-baseline-holdout
```

## Task-Defined Autonomous ACE Validation

This ablation adds only the authoritative label/task definition. Initial rules and all later candidates are
still induced by the model; candidate directions, keyword lists, precision/recall weights, and hand-written
initial rules remain absent.

First build the target-boundary evidence. This reads P2-dev only; P2-holdout is neither embedded nor paired.

```bash
/ssd3/qianxiyu/miniforge3/envs/myenv/bin/python \
  data_selection/build_finance_p2_contrast_pairs.py \
  --input data_selection_out/finance_p2_v3_temporal_validation/p2_dev_seed42.jsonl \
  --out-dir data_selection_out/finance_p2_dev_contrast_bge \
  --model-path /ssd3/qianxiyu/.cache/huggingface/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116 \
  --pair-count 16 \
  --device cuda:0
```

```bash
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python \
  agent_loop/ace_prompt_experiment.py \
  --autonomous \
  --task-definition-file rules/finance_advisor_task_definition.txt \
  --initial-contrast-input data_selection_out/finance_p2_dev_contrast_bge/p2_dev_contrast_pairs.jsonl \
  --initial-rule-candidates 5 \
  --task-config configs/finance_stock_intent_task_defined.json \
  --model-path /ssd3/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
  --source-input data_selection_out/finance_p1_v2_temporal_bge/p1_opt_selected.jsonl \
  --dev-input data_selection_out/finance_p2_v3_temporal_validation/p2_dev_seed42.jsonl \
  --holdout-input data_selection_out/finance_p2_v3_temporal_validation/p2_holdout_seed42.jsonl \
  --out-dir finance_ace_p2contrast_multiinit_out \
  --rounds 3 \
  --num-candidates 3 \
  --max-candidate-attempts 2 \
  --min-rule-length-ratio 0.55 \
  --max-rule-length-ratio 1.35 \
  --batch-size 512 \
  --tp-size 2 \
  --enforce-eager \
  --evaluate-baseline-holdout
```

The contrast selector uses the middle-high 50th-to-95th percentile of cross-label nearest-neighbor
similarities before diversity sampling. This removes almost identical contradictory labels and distant,
uninformative pairs without using task keywords. The five initial rules are independently induced from the task definition, balanced P1 examples, and the
same P2-dev contrast pairs. They are evaluated on P2-dev and the best binary-F1 rule is frozen as the
run baseline. Each later round still creates three autonomous rewrites. A failed round retains its parent
but does not terminate the search; the next round receives a different FP/FN slice and prior outcomes.

The exact historical day-bucketed P2 can be restored for reproducibility with:

```bash
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python \
  data_selection/restore_finance_p2_from_predictions.py
```

That historical file has no minute/hour intervals and must not be used to evaluate the temporal-input change.
Build the temporal P2 and its dev/holdout split from raw events with:

```bash
bash data_selection/run_finance_p2_temporal.sh
```

## P2-Dev Candidate Selection

The P2 script creates a deterministic label-stratified 50/50 split. Identical temporal sequences stay on
the same side; sequences carrying conflicting labels are quarantined in `audit_exact_label_conflicts.jsonl`.

```bash
/ssd3/qianxiyu/miniforge3/envs/vllm/bin/python \
  data_selection/split_finance_p2_validation.py \
  --input data_selection_out/finance_p2_v3_temporal/label_map_v2_security_events15_day7.jsonl \
  --out-dir data_selection_out/finance_p2_v3_temporal_validation \
  --dev-ratio 0.5 \
  --seed 42
```

Then run the same ACE loop with `p2_dev_seed42.jsonl` as `--dev-input` and
`p2_holdout_seed42.jsonl` as `--holdout-input`. P1-opt and P2-dev FP/FN are shown to the Reflector and
Curator; P2-holdout is never shown during rule generation or candidate selection.
