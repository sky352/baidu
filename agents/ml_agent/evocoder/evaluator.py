# -*- coding: utf-8 -*-
"""
This file define EvoCoderEvaluator
"""

import abc
import importlib.util
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass

from loongflow.agentsdk.logger.logger import get_logger
from loongflow.framework.pes.context import EvaluatorConfig
from loongflow.framework.pes.evaluator import LoongFlowEvaluator


@dataclass
class EvoCoderEvaluatorConfig:
    """
    Configuration class for EvoCoderEvaluator.
    """

    workspace_path: str = None
    timeout: int = 1800
    task_data_path: str = None
    selector_enabled: bool = False
    selector_source_hash: str = ""
    selector_policy_hash: str = ""


class EvoCoderEvaluator(LoongFlowEvaluator, abc.ABC):
    """
    EvoCoder Evaluator
    """

    def __init__(self, config: EvoCoderEvaluatorConfig):
        self.evaluator_config = config
        cfg = EvaluatorConfig(
            workspace_path=config.workspace_path,
            timeout=config.timeout,
            evaluate_code=self._get_evaluate_code(),
        )
        super().__init__(cfg)

    def _runtime_setup(self) -> str:
        """Inject task-local imports and immutable selector fingerprints."""

        task_data_path = self.evaluator_config.task_data_path
        paths = [task_data_path] if task_data_path else []
        environment = {
            "FEATURE_SELECTOR_SOURCE_HASH": self.evaluator_config.selector_source_hash,
            "FEATURE_SELECTOR_POLICY_HASH": self.evaluator_config.selector_policy_hash,
        }
        return (
            f"RUNTIME_PYTHON_PATHS = {paths!r}\n"
            "for runtime_path in RUNTIME_PYTHON_PATHS:\n"
            "    if runtime_path and runtime_path not in sys.path:\n"
            "        sys.path.append(runtime_path)\n"
            f"RUNTIME_ENVIRONMENT = {environment!r}\n"
            "for runtime_key, runtime_value in RUNTIME_ENVIRONMENT.items():\n"
            "    if runtime_value:\n"
            "        os.environ[runtime_key] = runtime_value\n"
        )

    @abc.abstractmethod
    def _get_evaluate_code(self) -> str:
        """
        get evaluation code
        """
        pass

    @staticmethod
    def _run_evaluate_target(evaluator_file_path: str, llm_file_path: str):
        """
        Run the evaluator code in a separate process and write results to a file.
        """
        base_dir = os.path.dirname(evaluator_file_path)
        output_file_path = os.path.join(base_dir, "evaluation_result.json")
        log_file_path = os.path.join(base_dir, "evaluation_process.log")

        log_fd = os.open(log_file_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(log_fd, 1)  # stdout
        os.dup2(log_fd, 2)  # stderr

        sys.stdout = open(1, "w", encoding="utf-8", closefd=False)
        sys.stderr = open(2, "w", encoding="utf-8", closefd=False)

        os.close(log_fd)

        logger = get_logger("EvoCoderEvaluator_Child")
        pid = os.getpid()
        logger.debug(
            f"[Child PID:{pid}] Started. Evaluator path: {evaluator_file_path}"
        )
        logger.debug(f"[Child PID:{pid}] Target LLM path: {llm_file_path}")

        try:
            # 1. Dynamically load the LLM code module
            spec = importlib.util.spec_from_file_location(
                "llm_code_module", llm_file_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Module spec creation failed for {llm_file_path}")

            llm_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(llm_module)
            # 2. Load EVOCODER_FILES variable
            if not hasattr(llm_module, "EVOCODER_FILES"):
                raise AttributeError("Invalid llm_code, EVOCODER_FILES not found")

            project_files = llm_module.EVOCODER_FILES
            if not isinstance(project_files, dict):
                raise TypeError("EVOCODER_FILES must be a dict")
            # 3. Write all project files to disk
            project_dir = os.path.dirname(llm_file_path)
            logger.debug(
                f"[Child PID:{pid}] Writing {len(project_files)} project files to {project_dir}"
            )

            for filename, content in project_files.items():
                full_path = os.path.join(project_dir, f"{filename}.py")
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write(content)

            # 4. Dynamically load evaluator code module
            spec = importlib.util.spec_from_file_location(
                "evaluator_code", evaluator_file_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(
                    f"Module spec creation failed for {evaluator_file_path}"
                )

            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not hasattr(mod, "evaluate"):
                raise AttributeError(
                    "The evaluator module must contain an 'evaluate' function."
                )
            # 5. Call evaluate with project directory
            start_time = time.time()
            result = mod.evaluate(project_dir)
            duration = time.time() - start_time
            logger.debug(f"[Child PID:{pid}] evaluate() finished in {duration:.4f}s.")
            if not isinstance(result, dict):
                raise TypeError(
                    f"The 'evaluate' function must return a dict, but got {type(result)}"
                )
            result_data = result

        except Exception as e:
            logger.error(f"[Child PID:{pid}] Exception occurred: {e}")
            logger.error(traceback.format_exc())
            result_data = {"error": str(e), "traceback": traceback.format_exc()}

        if "error" in result_data or result_data.get("score", 1) == 0:
            try:
                sys.stdout.flush(), sys.stderr.flush()
                if logs := open(log_file_path, "r", encoding="utf-8").read()[-3000:].strip():
                    result_data.setdefault("artifacts", {})["process_log"] = logs
            except Exception:
                pass

        try:
            with open(output_file_path, "w", encoding="utf-8") as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
        except Exception as write_err:
            logger.error(f"[Child PID:{pid}] Failed to write result file: {write_err}")
        logger.debug(f"[Child PID:{pid}] Process logic finished. Forcing exit.")
        logger.debug(
            f"Subprocess exit now. Result score: {result_data.get('score', '')}. "
            f"Result summary: {result_data.get('summary', '')}"
        )
        try:
            sys.stdout.flush(), sys.stderr.flush()
        except:
            pass
        os._exit(0)


COMMON_UTILS = """
def get_len(data):
    if data is None: return 0 
    if hasattr(data, 'shape'):
        shape = data.shape
        if not shape:  return 1
        return shape[0] 
    try: return len(data)
    except TypeError: return 1

def get_cols(data):
    if data is None: return 0

    if hasattr(data, 'shape'):
        shape = data.shape
        if not shape: return 1
        if len(shape) == 1: return 1
        return shape[1]

    if isinstance(data, (list, tuple)):
        if len(data) > 0 and isinstance(data[0], (list, tuple)):
            return len(data[0]) # List of List
        return 1 # List of Scalars

    return 1

def check_nan_inf_safe(data):
    import numpy as np
    try:
        data_type_str = str(type(data))

        # 1. PyTorch Tensor
        if 'torch' in data_type_str and 'Tensor' in data_type_str:
            import torch
            is_nan = torch.isnan(data).any().item()
            is_inf = torch.isinf(data).any().item()
            return is_nan or is_inf

        # 2. TensorFlow Tensor/Variable
        if 'tensorflow' in data_type_str and ('Tensor' in data_type_str or 'Variable' in data_type_str):
            import tensorflow as tf
            is_nan = tf.math.is_nan(data).numpy().any()
            is_inf = tf.math.is_inf(data).numpy().any()
            return is_nan or is_inf

        # 3. cuDF DataFrame/Series
        if 'cudf' in data_type_str and ('DataFrame' in data_type_str or 'Series' in data_type_str):
            import cupy as cp 
            arr = data.to_cupy() 
            return cp.isnan(arr).any().item() or cp.isinf(arr).any().item()

        # 4. CuPy ndarray
        if 'cupy' in data_type_str and 'ndarray' in data_type_str:
            import cupy as cp
            return cp.isnan(data).any().item() or cp.isinf(data).any().item()


        # 5. SciPy Sparse Matrix
        if hasattr(data, 'data') and hasattr(data, 'tocsr'):
            arr = data.data 
            return np.isnan(arr).any() or np.isinf(arr).any()

        # 6. NumPy/Pandas/List
        # np.array() solve Pandas DataFrame, NumPy array, and Python list
        arr = np.asarray(data)
        if arr.dtype.kind in 'iufc':
            return np.isnan(arr).any() or np.isinf(arr).any()

        return False

    except Exception:
        return False
"""


class EDAEvaluator(EvoCoderEvaluator):
    """evaluate eda code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import os, re, sys, traceback

{self._runtime_setup()}

def evaluate(temp_dir):
    report = None
    try:
        if temp_dir not in sys.path: sys.path.insert(0, temp_dir)
        import eda

        report = eda.eda()

        assert isinstance(report, str), "The eda() function must return a string."

        MAX_REPORT_LENGTH = 5000
        if len(report) > MAX_REPORT_LENGTH:
            return {{
                "score": 0.0, 
                "status": "validation_failed", 
                "summary": f"Report exceeds {{MAX_REPORT_LENGTH}} character limit (actual: {{len(report)}}). Please condense the report content."
            }}

        REQUIRED_PATTERNS = {{
            "Files": r"\*\*Files\*\*:",
            "Target": r"\*\*Target\*\*:",
            "Columns": r"\*\*Columns\*\*:",
            "Missing": r"\*\*Missing\*\*:",
        }}
        missing_keys = [k for k, p in REQUIRED_PATTERNS.items() if not re.search(p, report)]
        if missing_keys:
            return {{
                "score": 0.0, 
                "status": "validation_failed", 
                "summary": f"Missing keys (substring match): {{missing_keys}}. eda_info: {{report}}"
            }}

        return {{"score": 1.0, "status": "success", "summary": "EDA validation passed.", "artifacts": {{"eda_info": report}}}}
    except Exception as e:
        if report is None:
            report = "no report from eda function"
        return {{
            "score": 0.0, 
            "status": "validation_failed", 
            "summary": f"error info: {{e}}; eda_info() result: {{report}}", 
            "artifacts": {{"traceback": traceback.format_exc()}}
        }}
"""


class LoadDataEvaluator(EvoCoderEvaluator):
    """evaluate load data code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import sys,traceback
import os

{self._runtime_setup()}

{COMMON_UTILS}


def evaluate(temp_dir):
    try:
        if 'load_data' in sys.modules: del sys.modules['load_data']
        if temp_dir not in sys.path:
            sys.path.insert(0, temp_dir)

        import load_data

        try:
            result = load_data.load_data(validation_mode=True)
        except Exception as e:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"load_data execution crashed: {{str(e)}}",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        if not isinstance(result, (tuple, list)):
            return {{"score": 0.0, "status": "validation_failed",
                    "summary": f"Return value expected Tuple/List, got {{type(result)}}"}}

        if len(result) != 4:
            return {{"score": 0.0, "status": "validation_failed",
                    "summary": f"Expected 4 return values (X_train, y_train, X_test, test_ids), got {{len(result)}}"}}

        X_train, y_train, X_test, test_ids = result

        if get_len(X_train) == 0: return {{"score": 0.0, "status": "validation_failed",
                                    "summary": "X_train is empty."}}
        if get_len(y_train) == 0: return {{"score": 0.0, "status": "validation_failed", "summary": "y_train is empty."}}
        if get_len(X_test) == 0: return {{"score": 0.0, "status": "validation_failed", "summary": "X_test is empty."}}

        len_X_train = get_len(X_train)
        len_y_train = get_len(y_train)
        if len_X_train != len_y_train:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Training sample mismatch: X_train has {{len_X_train}} rows, y_train has {{len_y_train}} rows."
            }}

        len_X_test = get_len(X_test)
        len_test_ids = get_len(test_ids)
        if len_X_test != len_test_ids:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Test sample mismatch: X_test has {{len_X_test}} rows, test_ids has {{len_test_ids}} rows."
            }}

        cols_train = get_cols(X_train)
        cols_test = get_cols(X_test)

        return {{
            "score": 1.0,
            "status": "success",
            "summary": f"Data loaded successfully. Train: ({{len_X_train}}, {{cols_train}}), Test: ({{len_X_test}}, {{cols_test}})"
        }}

    except Exception as e:
        return {{
            "score": 0.0,
            "status": "validation_failed",
            "summary": f"Validation logic error: {{str(e)}}",
            "artifacts": {{"traceback": traceback.format_exc()}}
        }}

"""


# --- Stage 2: Get Splitter ---
class GetSplitterEvaluator(EvoCoderEvaluator):
    """evaluate get_splitter code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import sys, traceback, numpy as np, pandas as pd
import os
{self._runtime_setup()}
{COMMON_UTILS}

def evaluate(temp_dir):
    try:
        if 'get_splitter' in sys.modules: del sys.modules['get_splitter']
        if 'load_data' in sys.modules: del sys.modules['load_data']

        if temp_dir not in sys.path: sys.path.insert(0, temp_dir)
        import load_data
        import get_splitter

        X_train, y_train, _, _ = load_data.load_data(validation_mode=True)

        try:
            splitter = get_splitter.get_splitter(X_train, y_train)
        except Exception as e:
            return {{
                "score": 0.0, 
                "status": "validation_failed", 
                "summary": f"get_splitter instantiation failed: {{str(e)}}", 
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        if not hasattr(splitter, 'split'):
            return {{"score": 0.0, "status": "validation_failed", "summary": "Returned object missing 'split' method."}}

        if not hasattr(splitter, 'get_n_splits'):
            return {{"score": 0.0, "status": "validation_failed", "summary": "Returned object missing 'get_n_splits' method."}}

        try:
            generator = splitter.split(X_train, y_train)
            first_fold = next(generator, None)

            if first_fold is None:
                 return {{"score": 0.0, "status": "validation_failed", "summary": "Splitter produced no splits (generator is empty)."}}

            train_idx, val_idx = first_fold

            if not hasattr(train_idx, '__len__') or not hasattr(val_idx, '__len__'):
                return {{"score": 0.0, "status": "validation_failed", "summary": "Splitter must yield train/val indices."}}

            try:
                intersection = set(train_idx) & set(val_idx)
                if len(intersection) > 0:
                    return {{
                        "score": 0.0, 
                        "status": "validation_failed", 
                        "summary": f"Data Leakage detected! {{len(intersection)}} samples overlap between train and validation set."
                    }}
            except:
                pass

        except ValueError as ve:
            return {{
                "score": 0.0, 
                "status": "validation_failed", 
                "summary": f"Splitter incompatible with data logic: {{str(ve)}}. (Did you use StratifiedKFold on regression target?)",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}
        except Exception as e:
            return {{
                "score": 0.0, 
                "status": "validation_failed", 
                "summary": f"Splitter.split() failed execution: {{str(e)}}",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        return {{"score": 1.0, "status": "success", "summary": "get_splitter strategy is valid and executable."}}

    except Exception as e:
        return {{"score": 0.0, "status": "validation_failed", "summary": f"Validation logic error: {{str(e)}}", "artifacts": {{"traceback": traceback.format_exc()}}}}
"""


# --- Stage 3: Preprocess ---
class PreprocessEvaluator(EvoCoderEvaluator):
    """evaluate preprocess code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import os,sys,traceback,copy,pandas as pd,numpy as np

{self._runtime_setup()}

{COMMON_UTILS}

def evaluate(temp_dir):
    try:
        if 'preprocess' in sys.modules: del sys.modules['preprocess']
        if 'load_data' in sys.modules: del sys.modules['load_data']

        if temp_dir not in sys.path:
            sys.path.insert(0, temp_dir)

        import load_data
        selector_enabled = {self.evaluator_config.selector_enabled!r}
        expected_source_hash = {self.evaluator_config.selector_source_hash!r}
        expected_policy_hash = {self.evaluator_config.selector_policy_hash!r}
        selector_fit_calls = []
        if selector_enabled:
            if 'feature_selector' in sys.modules:
                del sys.modules['feature_selector']
            import feature_selector
            original_selector_fit = feature_selector.FrozenFeatureSelector.fit

            def audited_selector_fit(selector_instance, X_fit):
                selector_fit_calls.append({{
                    "rows": get_len(X_fit),
                    "columns": list(X_fit.columns) if hasattr(X_fit, "columns") else None,
                }})
                return original_selector_fit(selector_instance, X_fit)

            feature_selector.FrozenFeatureSelector.fit = audited_selector_fit
        import preprocess

        X_train, y_train, X_test, test_ids = load_data.load_data(validation_mode=True)

        try:
            result = preprocess.preprocess(X_train, y_train, X_train, y_train, X_test)
        except Exception as e:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"preprocess execution crashed: {{str(e)}}",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        if not isinstance(result, (tuple, list)) or len(result) != 5:
            return {{"score": 0.0, "status": "validation_failed",
                    "summary": f"Expected 5 return values, got {{type(result)}}"}}

        X_train_out, y_train_out, X_val_out, y_val_out, X_test_out = result

        if X_train_out is None or X_test_out is None or X_val_out is None or y_train_out is None or y_val_out is None:
            return {{"score": 0.0, "status": "validation_failed", "summary": "Output cannot be None."}}

        if get_len(X_train_out) != get_len(y_train_out):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Training data misaligned! X_train has {{get_len(X_train_out)}} rows, y_train has {{get_len(y_train_out)}} rows."
            }}

        if get_len(X_val_out) != get_len(y_val_out):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Validation data misaligned! X_val has {{get_len(X_val_out)}} rows, y_val has {{get_len(y_val_out)}} rows."
            }}

        cols_train = get_cols(X_train_out)
        cols_test = get_cols(X_test_out)

        if cols_train != cols_test:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Column mismatch! Train has {{cols_train}} cols, Test has {{cols_test}} cols."
            }}

        if check_nan_inf_safe(X_train_out):
            return {{"score": 0.0, "status": "validation_failed", "summary": "Output X_train contains NaN or Infinity."}}

        if check_nan_inf_safe(X_val_out):
            return {{"score": 0.0, "status": "validation_failed", "summary": "Output X_val contains NaN or Infinity."}}


        if hasattr(X_train_out, 'columns') and hasattr(X_test_out, 'columns'):
            c_train = list(X_train_out.columns)
            c_test = list(X_test_out.columns)

            if set(c_train) != set(c_test):
                return {{"score": 0.0, "status": "validation_failed", "summary": "Train/Test column names set mismatch."}}

        selector_artifacts = {{}}
        if selector_enabled:
            if len(selector_fit_calls) != 1:
                return {{
                    "score": 0.0,
                    "status": "validation_failed",
                    "summary": f"FrozenFeatureSelector.fit must be called exactly once; got {{len(selector_fit_calls)}}",
                }}
            if selector_fit_calls[0]["rows"] != get_len(X_train):
                return {{
                    "score": 0.0,
                    "status": "validation_failed",
                    "summary": "FrozenFeatureSelector.fit did not receive all fold-training rows.",
                }}
            for getter_name in ("get_selector_manifest", "get_feature_manifest"):
                if not callable(getattr(preprocess, getter_name, None)):
                    return {{
                        "score": 0.0,
                        "status": "validation_failed",
                        "summary": f"preprocess module must implement {{getter_name}}().",
                    }}

            selector_manifest = preprocess.get_selector_manifest()
            feature_manifest = preprocess.get_feature_manifest()
            if not isinstance(selector_manifest, dict):
                raise TypeError("get_selector_manifest() must return a dict")
            if not isinstance(feature_manifest, dict):
                raise TypeError("get_feature_manifest() must return a dict")
            required_selector_fields = [
                "manifest_version", "selector_version", "fit_rows",
                "input_feature_count", "selected_feature_count",
                "removed_feature_count", "selected_columns",
                "removed_by_reason", "source_hash", "policy_hash",
                "input_schema_hash", "selected_schema_hash",
                "uses_labels", "transforms",
            ]
            missing_selector_fields = [
                key for key in required_selector_fields if key not in selector_manifest
            ]
            if missing_selector_fields:
                raise ValueError(
                    f"Selector manifest missing fields: {{missing_selector_fields}}"
                )
            if selector_manifest["source_hash"] != expected_source_hash:
                raise ValueError("Selector source hash does not match the approved source")
            if selector_manifest["policy_hash"] != expected_policy_hash:
                raise ValueError("Selector policy hash does not match the approved policy")
            if selector_manifest["uses_labels"] is not False:
                raise ValueError("Selector manifest must report uses_labels=False")
            if int(selector_manifest["fit_rows"]) != get_len(X_train):
                raise ValueError("Selector manifest fit_rows is not fold-training row count")
            selected_columns = list(selector_manifest["selected_columns"])
            if len(selected_columns) != int(selector_manifest["selected_feature_count"]):
                raise ValueError("Selector selected-column accounting is inconsistent")
            removed_by_reason = selector_manifest["removed_by_reason"]
            if not isinstance(removed_by_reason, dict):
                raise TypeError("removed_by_reason must be a dict of column lists")
            removed_count = sum(len(columns) for columns in removed_by_reason.values())
            if removed_count != int(selector_manifest["removed_feature_count"]):
                raise ValueError("Selector removed-feature accounting is inconsistent")
            if (
                int(selector_manifest["input_feature_count"])
                != len(selected_columns) + removed_count
            ):
                raise ValueError("Selector input-feature accounting is inconsistent")
            transform_roles = {{
                item.get("dataset_role")
                for item in selector_manifest["transforms"]
                if isinstance(item, dict)
            }}
            if not {{"fold_train", "validation", "test"}}.issubset(transform_roles):
                raise ValueError(
                    "Selector must transform fold_train, validation, and test datasets"
                )
            required_feature_fields = [
                "manifest_version", "input_feature_names",
                "generated_feature_names", "selected_feature_names",
            ]
            missing_feature_fields = [
                key for key in required_feature_fields if key not in feature_manifest
            ]
            if missing_feature_fields:
                raise ValueError(
                    f"Feature manifest missing fields: {{missing_feature_fields}}"
                )
            if list(feature_manifest["selected_feature_names"]) != selected_columns:
                raise ValueError(
                    "Feature manifest selected_feature_names must match selector selected_columns"
                )
            if hasattr(X_train_out, "columns") and list(X_train_out.columns) != selected_columns:
                raise ValueError(
                    "Model-ready training columns must be the selector's selected columns"
                )
            selector_artifacts = {{
                "selector_manifest": selector_manifest,
                "feature_manifest": feature_manifest,
                "selector_fit_calls": selector_fit_calls,
            }}

        return {{"score": 1.0, "status": "success",
                "summary": f"Preprocess valid. Shape: ({{get_len(X_train_out)}}, {{get_cols(X_train_out)}})",
                "artifacts": selector_artifacts}}

    except Exception as e:
        return {{
            "score": 0.0,
            "status": "validation_failed",
            "summary": f"Validation logic error: {{str(e)}}",
            "artifacts": {{"traceback": traceback.format_exc()}}
        }}
"""


# --- Stage 4: Train and Predict ---
class TrainAndPredictEvaluator(EvoCoderEvaluator):
    """evaluate train and predict code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import os,numpy as np,sys,traceback

{self._runtime_setup()}

{COMMON_UTILS}

def evaluate(temp_dir):
    try:
        keys_to_remove = ['train_and_predict', 'preprocess', 'load_data']
        for key in keys_to_remove:
            if key in sys.modules:
                del sys.modules[key]

        if temp_dir not in sys.path:
            sys.path.insert(0, temp_dir)

        import load_data
        import preprocess
        import train_and_predict

        if not hasattr(train_and_predict, 'PREDICTION_ENGINES'):
            return {{"score": 0.0, "status": "validation_failed",
                    "summary": "Module missing 'PREDICTION_ENGINES' dictionary."}}

        engines = train_and_predict.PREDICTION_ENGINES
        if not engines:
            return {{"score": 0.0, "status": "validation_failed", "summary": "PREDICTION_ENGINES is empty."}}

        X_train, y_train, X_test, _ = load_data.load_data(validation_mode=True)
        X_train_processed, y_train_processed, X_val_processed, y_val_processed, X_test_processed = preprocess.preprocess(
            X_train, y_train, X_train, y_train, X_test
        )

        success_count = 0
        errors = []

        for name, train_func in engines.items():
            try:
                val_preds, test_preds = train_func(
                    X_train_processed, y_train_processed, X_val_processed, y_val_processed, X_test_processed
                )

                if val_preds is None or test_preds is None:
                    errors.append(f"Model '{{name}}' returned None.")
                    continue

                if get_len(val_preds) == 0:
                    errors.append(f"Model '{{name}}' val_preds is empty")
                    continue

                if get_len(test_preds) == 0:
                    errors.append(f"Model '{{name}}' test_preds is empty")
                    continue

                if check_nan_inf_safe(val_preds):
                    errors.append(f"Model '{{name}}' produced NaNs or Infs in val_preds.")
                    continue

                if check_nan_inf_safe(test_preds):
                    errors.append(f"Model '{{name}}' produced NaNs or Infs in test_preds.")
                    continue

                success_count += 1

            except Exception as model_e:
                errors.append(f"Model '{{name}}' crashed: {{str(model_e)}}\\nTraceback: {{traceback.format_exc()}}")

        total_engines = len(engines)
        if success_count == total_engines:
            return {{"score": 1.0, "status": "success", "summary": f"All {{success_count}} models passed validation."}}
        else:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Only {{success_count}}/{{total_engines}} passed. Errors: {{'; '.join(errors)}}"
            }}

    except Exception as e:
        return {{
            "score": 0.0,
            "status": "validation_failed",
            "summary": f"Validation logic internal error: {{str(e)}}",
            "artifacts": {{"traceback": traceback.format_exc()}}
        }}
"""


# --- Stage 5: Ensemble ---
class EnsembleEvaluator(EvoCoderEvaluator):
    """evaluate ensemble code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import sys, traceback, numpy as np, pandas as pd
import os

{self._runtime_setup()}

{COMMON_UTILS}

def evaluate(temp_dir):
    try:
        keys_to_remove = ['ensemble', 'train_and_predict', 'preprocess', 'load_data']
        for key in keys_to_remove:
            if key in sys.modules:
                del sys.modules[key]
        if temp_dir not in sys.path:
            sys.path.insert(0, temp_dir)

        import load_data
        import preprocess
        import train_and_predict
        import ensemble

        X_train, y_train, X_test, _ = load_data.load_data(validation_mode=True)

        X_train_processed, y_train_processed, X_val_processed, y_val_processed, X_test_processed = preprocess.preprocess(
            X_train, y_train, X_train, y_train, X_test
        )

        engines = train_and_predict.PREDICTION_ENGINES

        all_val_preds = {{}}
        all_test_preds = {{}}

        val_preds = None
        test_preds = None

        for model_name, train_func in engines.items():
            try:
                val_preds, test_preds = train_func(
                    X_train_processed, y_train_processed, X_val_processed, y_val_processed, X_test_processed
                )
                if val_preds is not None and test_preds is not None:
                    break
            except Exception as e:
                continue

        if val_preds is None or test_preds is None:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": "All models failed to produce valid outputs."
            }}

        for model_name in engines.keys():
            all_val_preds[model_name] = val_preds
            all_test_preds[model_name] = test_preds

        try:
            final_preds = ensemble.ensemble(all_val_preds, all_test_preds, y_train_processed)
        except Exception as e:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"ensemble execution crashed: {{str(e)}}",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        if final_preds is None:
            return {{"score": 0.0, "status": "validation_failed", "summary": "Ensemble returned None."}}

        len_out = get_len(final_preds)
        if len_out == 0:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Ensemble output is empty."
            }}

        if check_nan_inf_safe(final_preds):
            return {{"score": 0.0, "status": "validation_failed", "summary": "Ensemble output contains NaN or Infinity."}}

        return {{"score": 1.0, "status": "success", "summary": "Ensemble logic validated successfully."}}

    except Exception as e:
        return {{
            "score": 0.0,
            "status": "validation_failed",
            "summary": f"Validation logic error: {{str(e)}}",
            "artifacts": {{"traceback": traceback.format_exc()}}
        }}

"""


# --- Stage 6: Workflow ---
class WorkflowEvaluator(EvoCoderEvaluator):
    """evaluate workflow code"""

    def _get_evaluate_code(self) -> str:
        return f"""
import json, os, sys, time, pandas as pd, traceback

{self._runtime_setup()}

SELECTOR_ENABLED = {self.evaluator_config.selector_enabled!r}
EXPECTED_SELECTOR_SOURCE_HASH = {self.evaluator_config.selector_source_hash!r}
EXPECTED_SELECTOR_POLICY_HASH = {self.evaluator_config.selector_policy_hash!r}


def _manifest_from_record(record):
    if not isinstance(record, dict):
        raise TypeError("Each manifest record must be a dict")
    manifest = record.get("manifest", record)
    if not isinstance(manifest, dict):
        raise TypeError("Manifest payload must be a dict")
    return manifest


def _validate_selector_manifest(manifest):
    required = [
        "manifest_version", "selector_version", "fit_rows",
        "input_feature_count", "selected_feature_count",
        "removed_feature_count", "selected_columns",
        "removed_by_reason", "source_hash", "policy_hash",
        "input_schema_hash", "selected_schema_hash",
        "uses_labels", "transforms",
    ]
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Selector manifest missing fields: {{missing}}")
    if manifest["source_hash"] != EXPECTED_SELECTOR_SOURCE_HASH:
        raise ValueError("Selector manifest source hash mismatch")
    if manifest["policy_hash"] != EXPECTED_SELECTOR_POLICY_HASH:
        raise ValueError("Selector manifest policy hash mismatch")
    if manifest["uses_labels"] is not False:
        raise ValueError("Selector manifest must report uses_labels=False")
    if int(manifest["fit_rows"]) <= 0:
        raise ValueError("Selector manifest fit_rows must be positive")
    selected = list(manifest["selected_columns"])
    if len(selected) != int(manifest["selected_feature_count"]):
        raise ValueError("Selector selected-feature accounting is inconsistent")
    removed = manifest["removed_by_reason"]
    if not isinstance(removed, dict):
        raise TypeError("Selector removed_by_reason must be a dict")
    removed_count = sum(len(columns) for columns in removed.values())
    if removed_count != int(manifest["removed_feature_count"]):
        raise ValueError("Selector removed-feature accounting is inconsistent")
    if int(manifest["input_feature_count"]) != len(selected) + removed_count:
        raise ValueError("Selector input-feature accounting is inconsistent")
    roles = {{
        item.get("dataset_role")
        for item in manifest["transforms"]
        if isinstance(item, dict)
    }}
    if not {{"fold_train", "validation", "test"}}.issubset(roles):
        raise ValueError(
            "Each selector manifest must audit fold_train, validation, and test transforms"
        )
    return selected


def _validate_feature_manifest(manifest, selected_columns):
    required = [
        "manifest_version", "input_feature_names",
        "generated_feature_names", "selected_feature_names",
    ]
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Feature manifest missing fields: {{missing}}")
    for key in required[1:]:
        if not isinstance(manifest[key], list):
            raise TypeError(f"Feature manifest {{key}} must be a list")
    if list(manifest["selected_feature_names"]) != selected_columns:
        raise ValueError(
            "Feature manifest selected_feature_names does not match selector"
        )


def evaluate(temp_dir):
    try:
        if temp_dir not in sys.path: sys.path.insert(0, temp_dir)
        # import all modules
        import load_data
        import get_splitter
        import preprocess
        import train_and_predict
        import ensemble
        import workflow

        # check if workflow run successfully
        try:
            result = workflow.workflow()
        except Exception as e:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"workflow execution crashed: {{str(e)}}",
                "artifacts": {{"traceback": traceback.format_exc()}}
            }}

        assert isinstance(result, dict), "The workflow() function must return a dict."

        # check required keys
        REQUIRED_KEYS = [
            "submission_file_path",
            "oof_submission_file_path",
            "oof_answer_file_path",
            "oof_coverage",
            "prediction_stats",
        ]
        if SELECTOR_ENABLED:
            REQUIRED_KEYS.extend([
                "selector_manifests",
                "feature_manifests",
                "selector_manifest_path",
                "feature_manifest_path",
            ])
        missing_keys = [k for k in REQUIRED_KEYS if k not in result]
        if missing_keys:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Missing required keys in workflow result: {{missing_keys}}",
                "artifacts": {{"workflow": result}}
            }}

        # check submission files exist
        submission_file = result.get("submission_file_path")
        if not os.path.isfile(submission_file):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Test submission file not found: {{submission_file}}",
                "artifacts": {{"workflow": result}}
            }}

        oof_submission_file = result.get("oof_submission_file_path")
        if not os.path.isfile(oof_submission_file):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"OOF submission file not found: {{oof_submission_file}}",
                "artifacts": {{"workflow": result}}
            }}

        oof_answer_file = result.get("oof_answer_file_path")
        if not os.path.isfile(oof_answer_file):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"OOF answer file not found: {{oof_answer_file}}",
                "artifacts": {{"workflow": result}}
            }}

        oof_coverage = result.get("oof_coverage")
        if isinstance(oof_coverage, bool) or not isinstance(oof_coverage, (int, float)):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"oof_coverage must be numeric in [0,1], got {{type(oof_coverage).__name__}}",
                "artifacts": {{"workflow": result}}
            }}
        oof_coverage = float(oof_coverage)
        if oof_coverage < 0.0 or oof_coverage > 1.0:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"oof_coverage must be in [0,1], got {{oof_coverage}}",
                "artifacts": {{"workflow": result}}
            }}

        # csv-level validation
        try:
            submission_df = pd.read_csv(submission_file)
            oof_submission_df = pd.read_csv(oof_submission_file)
            oof_answer_df = pd.read_csv(oof_answer_file)
        except Exception as e:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Failed to read workflow csv artifacts: {{e}}",
                "artifacts": {{"workflow": result}}
            }}

        if submission_df.empty:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": "Final submission csv is empty.",
                "artifacts": {{"workflow": result}}
            }}
        if oof_submission_df.empty:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": "OOF submission csv is empty.",
                "artifacts": {{"workflow": result}}
            }}
        if oof_answer_df.empty:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": "OOF answer csv is empty.",
                "artifacts": {{"workflow": result}}
            }}

        # final submission and oof submission should share the same prediction schema
        submission_cols = list(submission_df.columns)
        oof_submission_cols = list(oof_submission_df.columns)
        if submission_cols != oof_submission_cols:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": "Column mismatch between final submission and OOF submission.",
                "artifacts": {{
                    "workflow": result,
                    "final_submission_columns": submission_cols,
                    "oof_submission_columns": oof_submission_cols,
                }}
            }}

        # oof submission and oof answer should align row-wise
        if len(oof_submission_df) != len(oof_answer_df):
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Row count mismatch: oof_submission={{len(oof_submission_df)}}, oof_answer={{len(oof_answer_df)}}",
                "artifacts": {{"workflow": result}}
            }}

        missing_answer_cols = [col for col in oof_submission_cols if col not in oof_answer_df.columns]
        if missing_answer_cols:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"oof_answer_file_path is missing required submission columns: {{missing_answer_cols}}",
                "artifacts": {{
                    "workflow": result,
                    "oof_submission_columns": oof_submission_cols,
                    "oof_answer_columns": list(oof_answer_df.columns),
                }}
            }}

        if SELECTOR_ENABLED:
            selector_manifests = result["selector_manifests"]
            feature_manifests = result["feature_manifests"]
            if not isinstance(selector_manifests, dict):
                raise TypeError("selector_manifests must be a dict")
            if not isinstance(feature_manifests, dict):
                raise TypeError("feature_manifests must be a dict")
            selector_folds = selector_manifests.get("folds")
            feature_folds = feature_manifests.get("folds")
            if not isinstance(selector_folds, list) or not selector_folds:
                raise ValueError("selector_manifests.folds must be a non-empty list")
            if not isinstance(feature_folds, list) or not feature_folds:
                raise ValueError("feature_manifests.folds must be a non-empty list")
            if len(selector_folds) != len(feature_folds):
                raise ValueError("Selector and feature fold manifest counts differ")
            if not isinstance(selector_manifests.get("final_refit"), dict):
                raise ValueError("selector_manifests.final_refit is required")
            if not isinstance(feature_manifests.get("final_refit"), dict):
                raise ValueError("feature_manifests.final_refit is required")

            for selector_record, feature_record in zip(selector_folds, feature_folds):
                selector_manifest = _manifest_from_record(selector_record)
                feature_manifest = _manifest_from_record(feature_record)
                selected_columns = _validate_selector_manifest(selector_manifest)
                _validate_feature_manifest(feature_manifest, selected_columns)

            final_selector_manifest = _manifest_from_record(
                selector_manifests["final_refit"]
            )
            final_feature_manifest = _manifest_from_record(
                feature_manifests["final_refit"]
            )
            final_selected_columns = _validate_selector_manifest(
                final_selector_manifest
            )
            _validate_feature_manifest(
                final_feature_manifest, final_selected_columns
            )

            selector_manifest_path = result["selector_manifest_path"]
            feature_manifest_path = result["feature_manifest_path"]
            for manifest_path in (selector_manifest_path, feature_manifest_path):
                if not os.path.isfile(manifest_path):
                    raise FileNotFoundError(
                        f"Manifest artifact not found: {{manifest_path}}"
                    )
            with open(selector_manifest_path, "r", encoding="utf-8") as handle:
                persisted_selector_manifests = json.load(handle)
            with open(feature_manifest_path, "r", encoding="utf-8") as handle:
                persisted_feature_manifests = json.load(handle)
            if persisted_selector_manifests != selector_manifests:
                raise ValueError(
                    "Persisted selector manifests differ from workflow result"
                )
            if persisted_feature_manifests != feature_manifests:
                raise ValueError(
                    "Persisted feature manifests differ from workflow result"
                )

        # check prediction_stats structure
        prediction_stats = result["prediction_stats"]
        assert isinstance(prediction_stats, dict), "prediction_stats must be a dict."

        REQUIRED_STAT_KEYS = ["oof", "test"]
        missing_stat_keys = [k for k in REQUIRED_STAT_KEYS if k not in prediction_stats]
        if missing_stat_keys:
            return {{
                "score": 0.0,
                "status": "validation_failed",
                "summary": f"Missing keys in prediction_stats: {{missing_stat_keys}}",
                "artifacts": {{"workflow": result}}
            }}
        # check oof and test structure
        REQUIRED_FIELDS = ["mean", "std", "min", "max"]
        for stat_key in REQUIRED_STAT_KEYS:
            stat_obj = prediction_stats[stat_key]
            assert isinstance(stat_obj, dict), f"prediction_stats[{{stat_key}}] must be a dict."

            missing_fields = [f for f in REQUIRED_FIELDS if f not in stat_obj]
            if missing_fields:
                return {{
                    "score": 0.0,
                    "status": "validation_failed",
                    "summary": f"Missing fields in prediction_stats[{{stat_key}}]: {{missing_fields}}",
                    "artifacts": {{"workflow": result}}
                }}

            # check field types are numeric
            for field in REQUIRED_FIELDS:
                value = stat_obj[field]
                if not isinstance(value, (int, float)):
                    return {{
                        "score": 0.0,
                        "status": "validation_failed",
                        "summary": f"prediction_stats[{{stat_key}}][{{field}}] must be numeric, got {{type(value).__name__}}",
                        "artifacts": {{"workflow": result}}
                    }}
        return {{
            "score": 1.0,
            "status": "success",
            "summary": "workflow validation passed and submission files created.",
            "artifacts": {{"workflow": result}}
        }}

    except Exception as e:
        return {{"score": 0.0, "status": "validation_failed", "summary": f"{{e}}", "artifacts": {{"traceback": traceback.format_exc()}}}}
"""
