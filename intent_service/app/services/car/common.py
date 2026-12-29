#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汽车意图后端（常驻 / 按需单卡）共用的请求模型与输入输出路径工具。"""
import os
from typing import List

from fastapi import HTTPException
from pydantic import BaseModel, field_validator

from app.core.car.resident import derive_output_path
from app.utils.paths import OUTPUT_DIR, safe_path_segment


class ModelParams(BaseModel):
    """模型推理参数。"""

    model: str = ""
    batch_size: int = 512
    max_seq_len: int = 8192
    tp_size: int = 1
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0


class OutputConfig(BaseModel):
    """输出目录配置。"""

    user: str = "default"
    project: str = "default"

    @field_validator("user", "project")
    @classmethod
    def _single_segment(cls, value: str) -> str:
        return safe_path_segment(value)


def normalize_inputs(req) -> List[str]:
    """标准化并校验输入文件列表。"""
    if req.input_paths:
        inputs = [p for p in req.input_paths if p and str(p).strip()]
    elif req.input_path:
        inputs = [req.input_path]
    elif req.input_file:
        inputs = [req.input_file]
    else:
        raise HTTPException(status_code=400, detail="missing input_file/input_path/input_paths")

    abs_inputs: List[str] = []
    for path in inputs:
        abs_path = os.path.abspath(path)
        if not os.path.exists(abs_path):
            raise HTTPException(status_code=400, detail=f"input not found: {abs_path}")
        if not (abs_path.lower().endswith(".json") or abs_path.lower().endswith(".csv")):
            raise HTTPException(status_code=400, detail=f"car input only supports .json/.csv, got: {abs_path}")
        abs_inputs.append(abs_path)
    return abs_inputs


def make_out_path(req, inputs: List[str], in_path: str) -> str:
    """根据请求和输入文件生成输出路径。"""
    cfg = req.output_config
    if cfg:
        base_dir = OUTPUT_DIR / cfg.user / cfg.project / "result"
        base_dir.mkdir(parents=True, exist_ok=True)
        stem, _ = os.path.splitext(os.path.basename(in_path))
        return str(base_dir / f"output_{stem}.json")

    if not req.output_path:
        return os.path.abspath(derive_output_path(in_path, prefix="output_"))

    out_path = os.path.abspath(req.output_path)
    if len(inputs) == 1:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        return out_path

    os.makedirs(out_path, exist_ok=True)
    stem, _ = os.path.splitext(os.path.basename(in_path))
    return os.path.join(out_path, f"output_{stem}.json")
