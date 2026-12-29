# PaperSearchQA Experiment Scripts

This directory is for local PaperSearchQA experiment code added on top of the
original Search-R1 repository.

Current entrypoints:

- `launch_retriever.sh`: launch the PaperSearchQA 16M PubMed retriever.
- `evaluate_baseline.sh`: run the Search-R1 baseline on PaperSearchQA test.
- `evaluate_no_retrieval.sh`: run the no-retrieval direct-answer baseline on PaperSearchQA test.
- `summarize_metrics.py`: summarize EM/F1/cost/efficiency metrics from a JSONL result file.
- `build_continue_value_dataset.py`: extract search decision nodes, select key nodes, and run stop-vs-continue counterfactual rollouts for continue-value supervision.
- `analyze_deltaq_stability.py`: compare two independent counterfactual runs on the same nodes and report Delta-Q test-retest stability.
- `build_value_head_dataset.py`: build supervised state datasets for value / quality modeling.
- `train_value_aware_model.py`: train a shared Value Head + continue/stop classifier + Quality Head model.
- `evaluate_value_aware_model.py`: evaluate the value-aware model and replay offline stopping decisions.
- `prepare_proposal_experiments.py`: generate a proposal-aligned run directory with executable stage scripts.

Repository files outside this directory may still need small edits when the
experiment requires changing existing core logic, but all newly added helper
scripts should live here.
