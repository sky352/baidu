# rl_intent 训练排障说明

本文档基于 `/home/qianxiyu/task/call_analyse_task/rl_intent` 项目最近一轮实际排障过程整理，重点记录：

- 报错现象
- 背后的知识点
- 已采取的修复措施
- 当前建议的运行方式


## 1. 当前建议的默认运行方式

当前项目建议直接使用：

```bash
bash /home/qianxiyu/task/call_analyse_task/rl_intent/run_docker.sh
```

不再使用 `docker-compose` 入口。

当前默认配置为：

- 训练卡：`0,1,2,3`
- 评估卡：`2,3`
- rollout backend：`transformers`
- `NUM_GENERATIONS=2`
- `MAX_PROMPT_LENGTH=128`
- `MAX_NEW_TOKENS=32`

说明：

- 之所以默认改成 `ROLLOUT_BACKEND=transformers`，是因为当前 `TRL + PEFT LoRA + FSDP + vLLM rollout` 组合存在稳定性问题。
- 之所以训练改成 4 卡，是因为 `transformers rollout` 会在训练卡上直接做生成，显存压力明显增大。


## 2. 已确认的核心结论

### 2.1 `FSDP + PEFT LoRA + vLLM rollout` 当前不稳定

在当前环境下，下面这个组合不建议继续作为默认方案：

- `FSDP`
- `PEFT LoRA`
- `TRL GRPO`
- `vLLM server rollout`

根因是 `TRL` 在同步权重到 vLLM 时，会调用 `model.merge_adapter()`；而 FSDP 下参数是分片的，这一步容易在 LoRA 合并时出张量形状问题。

典型报错：

```text
RuntimeError: inconsistent tensor size, expected tensor [32768] and src [16384]
```

结论：

- 保留 FSDP 时，默认改用 `ROLLOUT_BACKEND=transformers`
- 如果一定要用 vLLM rollout，就不要再和当前这套 FSDP LoRA 方案绑定


### 2.2 `destroy_process_group() was not called` 往往只是后续告警

典型日志：

```text
WARNING: destroy_process_group() was not called before program exit
```

这通常不是根因，而是某个 rank 先因为真正错误退出后，`torchrun` 没来得及优雅清理 NCCL 进程组。

排查时应优先看它前面的第一个 Python 异常。


### 2.3 `[cleanup] 杀死占用端口 8500 的进程 ...` 是正常清理

典型日志：

```text
[cleanup] 杀死占用端口 8500 的进程 pid=460
```

这不是故障根因，而是 `run_pipeline.sh` 在启动新的 vLLM server 前，主动清理上一次残留的端口占用。


## 3. 具体错误、知识点与处理措施

### 3.1 vLLM `custom_all_reduce` 初始化失败

典型报错：

```text
Failed: Cuda error /workspace/csrc/custom_all_reduce.cuh:455 'invalid argument'
RuntimeError: Engine core initialization failed
```

知识点：

- 这是 vLLM 多卡通信路径里的 `custom all reduce` 初始化失败。
- 这类错误常见于当前 GPU 拓扑、P2P 能力、容器环境或 vLLM 自定义通信实现不兼容。

已采取措施：

- 在 `evaluate.py` 中默认对 `LLM(...)` 传 `disable_custom_all_reduce=True`
- 在 server 模式下，为 `trl vllm-serve` 增加本地补丁，使其内部构造 `LLM(...)` 时同样关闭 `custom all reduce`

涉及文件：

- `/home/qianxiyu/task/call_analyse_task/rl_intent/evaluate.py`
- `/home/qianxiyu/task/call_analyse_task/rl_intent/patch_trl_vllm_serve.py`
- `/home/qianxiyu/task/call_analyse_task/rl_intent/run_pipeline.sh`


### 3.2 `trl vllm-serve` 不接受 `--disable-custom-all-reduce`

典型报错：

```text
ValueError: Some specified arguments are not used by the HfArgumentParser:
['--disable-custom-all-reduce']
```

知识点：

- 不是 vLLM 不支持，而是 `trl vllm-serve` 这层 CLI 没把该参数暴露出来。
- 也就是说：`LLM(...)` 可以接受，但 `trl` 命令行不能直接传。

已采取措施：

- 不再从命令行直接传 `--disable-custom-all-reduce`
- 改为启动前补丁 `trl/scripts/vllm_serve.py`，在其内部 `LLM(...)` 构造处注入该参数


### 3.3 `GRPO requires at least 2 generations per prompt`

典型报错：

```text
ValueError: GRPO requires at least 2 generations per prompt to calculate the advantages.
You provided 1
```

知识点：

- GRPO 至少需要每个 prompt 生成 2 个候选，才能计算 advantage。
- `num_generations=1` 在算法层面就不成立。

已采取措施：

- `run_pipeline.sh` 默认改为 `NUM_GENERATIONS=2`
- `run_docker.sh` 默认改为 `NUM_GENERATIONS=2`
- `train_grpo.py` 增加前置校验，参数小于 2 时在训练启动前直接报错


### 3.4 `Ignoring unsupported GRPOConfig fields: max_prompt_length`

典型日志：

```text
Ignoring unsupported GRPOConfig fields for this trl version: max_prompt_length
```

知识点：

- 当前 `trl` 版本的 `GRPOConfig` 不支持 `max_prompt_length` 字段。
- 这不是致命错误，只是该字段被兼容层忽略了。

结论：

- 这是信息提示，不是根因
- 不需要优先处理


### 3.5 `FSDP + vLLM rollout` 下 LoRA merge 形状不一致

典型报错：

```text
RuntimeError: inconsistent tensor size, expected tensor [32768] and src [16384]
```

知识点：

- `TRL` 在同步 LoRA 权重到 vLLM 时会 `merge_adapter()`
- 但 FSDP 下部分参数是分片的，不适合在这种状态下直接 merge LoRA
- 结果就是某些 rank 只拿到半片张量，合并时形状对不上

已采取措施：

- 默认 rollout backend 从 `server` 改为 `transformers`
- 在训练脚本里增加显式校验：`use_vllm + fsdp` 时直接提前报清楚原因


### 3.6 `transformers rollout` 下显存不足

典型报错：

```text
torch.OutOfMemoryError: CUDA out of memory
```

知识点：

- `ROLLOUT_BACKEND=transformers` 时，生成阶段直接在训练模型上执行
- 这会显著提高训练卡上的显存占用
- 尤其在 `Qwen3-30B-A3B` 这类模型下，prompt 长度和生成长度都非常敏感

已采取措施：

- 默认训练卡从 `0,1` 提升为 `0,1,2,3`
- 默认将 `MAX_PROMPT_LENGTH` 从 `256` 降到 `128`
- 默认将 `MAX_NEW_TOKENS` 从 `64` 降到 `32`

建议补充动作：

- 训练前检查是否有其他进程占用训练卡显存
- 如果仍 OOM，可继续降低 `MAX_PROMPT_LENGTH` 或 `MAX_NEW_TOKENS`


### 3.7 `float != c10::BFloat16` 的 dtype 冲突

典型报错：

```text
RuntimeError: expected mat1 and mat2 to have the same dtype,
but got: float != c10::BFloat16
```

知识点：

- `Qwen3MoeRMSNorm` 在 forward 中会把激活临时转成 `float32`，这是模型实现里的数值稳定策略
- LoRA 路径里如果 `lora_A/lora_B` 权重是 `bf16`，而输入此时是 `float32`，进入线性层就会 dtype 不匹配
- 在 FSDP 下，这个问题更容易被放大，因为 FSDP 混合精度会再次处理子模块参数

已采取措施：

- 不再强制 `autocast_adapter_dtype=False`
- 不再对整个 PEFT 模型统一执行 `model.to(dtype=torch.bfloat16)`
- 显式把 LoRA 的 `lora_A` / `lora_B` 参数提升到 `float32`
- 在 FSDP 模式下设置：

```text
FSDP_IGNORED_MODULES=.*lora_(A|B).*
```

目的：

- 让 LoRA adapter 保持 `fp32`
- 避免 FSDP 再对 LoRA 子模块进行混合精度包装，从而再次引入 `float32/bf16` 冲突

涉及文件：

- `/home/qianxiyu/task/call_analyse_task/rl_intent/train_grpo.py`


### 3.8 `run_pipeline.sh: line 46: tion: command not found`

知识点：

- 当前脚本里第 46 行实际是空行，本身不会执行 `tion`
- 该报错更像是旧脚本或曾经残缺的脚本内容导致的历史问题

结论：

- 不是当前版本脚本里的稳定问题
- 如果再次出现，应先确认实际执行的是不是最新脚本内容


## 4. 当前代码层面已经做过的关键改动

### 4.1 运行入口相关

- 删除 `docker-compose` 入口
- 默认使用 `run_docker.sh`
- 默认训练卡改为 4 卡
- 默认 rollout backend 改为 `transformers`

### 4.2 vLLM 相关

- `evaluate.py` 默认关闭 `custom all reduce`
- server 模式下通过 `patch_trl_vllm_serve.py` 补丁关闭 `custom all reduce`

### 4.3 训练稳定性相关

- `NUM_GENERATIONS` 默认改为 `2`
- 增加 `num_generations < 2` 的前置检查
- 增加 `use_vllm + fsdp` 的前置检查
- 缩短默认 prompt / completion 长度
- 调整 LoRA 参数 dtype 及 FSDP 对 LoRA 的处理


## 5. 如果后面还要继续排障，建议优先顺序

1. 先看第一条 Python 异常，不要先看 `destroy_process_group` 之类的收尾告警
2. 先确认当前实际生效的环境变量，而不是只看脚本默认值
3. 先确认当前是不是在用 `run_docker.sh`
4. 如果是显存问题，优先从长度和训练卡数量下手
5. 如果是 `vLLM + FSDP` 相关错误，优先切回 `transformers rollout`
6. 如果是 dtype 问题，优先检查 LoRA adapter 是否被重新 cast 成 `bf16`


## 6. 推荐重跑前检查项

```bash
unset TRAINER_GPUS
unset ROLLOUT_BACKEND
unset MAX_PROMPT_LENGTH
unset MAX_NEW_TOKENS
unset NUM_GENERATIONS
bash /home/qianxiyu/task/call_analyse_task/rl_intent/run_docker.sh
```

这样可以避免旧的 shell 环境变量覆盖脚本里已经修改过的默认配置。

