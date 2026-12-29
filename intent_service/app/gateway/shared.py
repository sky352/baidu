#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汽车/家装共享网关入口。

实现与单卡网关共用 app.gateway.single_gpu；共享意图后端路由由
SHARED_INTENT_BACKEND_ENABLED / SHARED_INTENT_BACKEND 环境变量开启。
"""
import os

os.environ.setdefault("BOS_OUT_PREFIX", "intent_dataset")

from app.gateway.single_gpu import app  # noqa: E402,F401
