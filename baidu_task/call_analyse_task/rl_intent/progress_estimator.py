"""
Progress Estimator Callback
训练进度预估 + reward 收敛趋势分析 + 早停判断

功能：
1. ETA 预估（基于滑动平均 step 耗时）
2. reward / loss 移动平均 + 收敛趋势判断
3. 可选早停（reward 连续 N 步不提升）
4. 训练结束时打印完整统计报告
"""
import time
import json
import os
from collections import deque
from pathlib import Path
from typing import Optional

from transformers import TrainerCallback, TrainerControl, TrainerState
from transformers import TrainingArguments


class ProgressEstimatorCallback(TrainerCallback):
    """
    训练进度预估回调

    Args:
        log_every_n_steps: 每隔 N 步打印进度报告（默认 5）
        reward_window: reward 移动平均窗口大小（默认 10）
        early_stop_patience: reward 连续无提升的容忍步数，0 = 不早停（默认 0）
        early_stop_min_delta: reward 提升的最小阈值（默认 0.01）
        report_path: 训练报告保存路径，None = 不保存
    """

    def __init__(
        self,
        log_every_n_steps: int = 5,
        reward_window: int = 10,
        early_stop_patience: int = 0,
        early_stop_min_delta: float = 0.01,
        report_path: Optional[str] = None,
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.reward_window = reward_window
        self.early_stop_patience = early_stop_patience
        self.early_stop_min_delta = early_stop_min_delta
        self.report_path = report_path

        # 时间追踪
        self._train_start: float = 0.0
        self._step_start: float = 0.0
        self._step_times: deque = deque(maxlen=50)

        # 指标追踪
        self._rewards: list = []
        self._losses: list = []
        self._reward_window_values: deque = deque(maxlen=reward_window)

        # 早停状态
        self._best_reward_ma: float = float("-inf")
        self._no_improve_count: int = 0

        # 里程碑记录
        self._milestones: list = []

    # ─────────────────────────────────────────────
    # Trainer 生命周期钩子
    # ─────────────────────────────────────────────

    def on_train_begin(self, args: TrainingArguments, state: TrainerState,
                       control: TrainerControl, **kwargs):
        self._train_start = time.time()
        self._is_rank0 = int(os.environ.get("RANK", "0")) == 0
        if self._is_rank0:
            print(f"\n{'=' * 60}")
            print(f"  Progress Estimator 已启动")
            print(f"  总步数: {state.max_steps}  |  报告间隔: 每 {self.log_every_n_steps} 步")
            if self.early_stop_patience > 0:
                print(f"  早停: patience={self.early_stop_patience}, min_delta={self.early_stop_min_delta}")
            else:
                print(f"  早停: 未启用")
            print(f"{'=' * 60}\n")

    def on_step_begin(self, args: TrainingArguments, state: TrainerState,
                      control: TrainerControl, **kwargs):
        self._step_start = time.time()

    def on_step_end(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        if not self._is_rank0:
            return

        step_time = time.time() - self._step_start
        self._step_times.append(step_time)

        # 从 state.log_history 提取最新指标
        reward, loss = self._extract_latest_metrics(state)

        if reward is not None:
            self._rewards.append((state.global_step, reward))
            self._reward_window_values.append(reward)

        if loss is not None:
            self._losses.append((state.global_step, loss))

        # 定期打印进度报告
        if state.global_step % self.log_every_n_steps == 0 and state.global_step > 0:
            self._print_progress(state)

        # 早停检查
        if self.early_stop_patience > 0 and len(self._reward_window_values) >= self.reward_window:
            current_ma = sum(self._reward_window_values) / len(self._reward_window_values)

            if current_ma > self._best_reward_ma + self.early_stop_min_delta:
                self._best_reward_ma = current_ma
                self._no_improve_count = 0
            else:
                self._no_improve_count += 1

            if self._no_improve_count >= self.early_stop_patience:
                print(f"\n{'!' * 60}")
                print(f"  早停触发: reward 移动平均连续 {self._no_improve_count} 步无提升")
                print(f"  最佳 reward MA: {self._best_reward_ma:.4f}")
                print(f"  当前 reward MA: {current_ma:.4f}")
                print(f"{'!' * 60}\n")
                control.should_training_stop = True

    def on_evaluate(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        if not self._is_rank0:
            return

        metrics = kwargs.get("metrics", {})
        eval_reward = metrics.get("eval_reward", metrics.get("eval_mean_reward"))
        eval_loss = metrics.get("eval_loss")

        milestone = {
            "step": state.global_step,
            "elapsed": round(time.time() - self._train_start, 1),
        }
        if eval_reward is not None:
            milestone["eval_reward"] = round(eval_reward, 4)
        if eval_loss is not None:
            milestone["eval_loss"] = round(eval_loss, 4)

        self._milestones.append(milestone)

        if eval_reward is not None or eval_loss is not None:
            parts = [f"  [Eval @ step {state.global_step}]"]
            if eval_reward is not None:
                parts.append(f"reward={eval_reward:.4f}")
            if eval_loss is not None:
                parts.append(f"loss={eval_loss:.4f}")
            print("  ".join(parts))

    def on_train_end(self, args: TrainingArguments, state: TrainerState,
                     control: TrainerControl, **kwargs):
        if not self._is_rank0:
            return
        self._print_final_report(state)

    # ─────────────────────────────────────────────
    # 内部方法
    # ─────────────────────────────────────────────

    def _extract_latest_metrics(self, state: TrainerState):
        """从 state.log_history 提取最近一条的 reward 和 loss"""
        reward = None
        loss = None

        if not state.log_history:
            return reward, loss

        latest = state.log_history[-1]

        # trl GRPOTrainer 可能用不同的 key
        for key in ("reward", "mean_reward", "reward_mean", "rewards/mean"):
            if key in latest:
                reward = latest[key]
                break

        for key in ("loss", "train_loss"):
            if key in latest:
                loss = latest[key]
                break

        return reward, loss

    def _print_progress(self, state: TrainerState):
        """打印进度报告"""
        elapsed = time.time() - self._train_start
        current_step = state.global_step
        total_steps = state.max_steps if state.max_steps > 0 else state.num_train_epochs * state.steps_in_epoch

        if total_steps <= 0:
            return

        # ETA 计算
        avg_step_time = sum(self._step_times) / len(self._step_times)
        remaining_steps = total_steps - current_step
        eta_seconds = remaining_steps * avg_step_time

        progress_pct = current_step / total_steps * 100

        # 进度条
        bar_width = 25
        filled = int(bar_width * current_step / total_steps)
        bar = "█" * filled + "░" * (bar_width - filled)

        # 构建输出
        lines = [
            f"\n  ┌─ Progress [{bar}] {progress_pct:.1f}%",
            f"  │  Step: {current_step}/{total_steps}  |  "
            f"已用: {self._format_time(elapsed)}  |  "
            f"ETA: {self._format_time(eta_seconds)}",
            f"  │  平均步耗时: {avg_step_time:.1f}s  |  "
            f"最近步耗时: {self._step_times[-1]:.1f}s",
        ]

        # reward 趋势
        if self._reward_window_values:
            current_ma = sum(self._reward_window_values) / len(self._reward_window_values)
            latest_reward = self._reward_window_values[-1]

            trend = self._get_trend_symbol()
            lines.append(
                f"  │  Reward: 最新={latest_reward:.4f}  "
                f"MA({self.reward_window})={current_ma:.4f}  "
                f"趋势: {trend}"
            )

        # loss
        if self._losses:
            latest_loss = self._losses[-1][1]
            lines.append(f"  │  Loss: {latest_loss:.4f}")

        lines.append(f"  └{'─' * 50}")

        print("\n".join(lines))

    def _get_trend_symbol(self) -> str:
        """根据 reward 历史判断趋势"""
        values = list(self._reward_window_values)
        if len(values) < 3:
            return "→ (数据不足)"

        # 比较前半和后半的平均值
        mid = len(values) // 2
        first_half = sum(values[:mid]) / mid
        second_half = sum(values[mid:]) / (len(values) - mid)
        diff = second_half - first_half

        if diff > self.early_stop_min_delta:
            return "↑ 上升"
        elif diff < -self.early_stop_min_delta:
            return "↓ 下降"
        else:
            return "→ 平稳"

    def _print_final_report(self, state: TrainerState):
        """训练结束后打印完整统计报告"""
        total_time = time.time() - self._train_start

        print(f"\n{'=' * 60}")
        print(f"  训练完成 - 统计报告")
        print(f"{'=' * 60}")
        print(f"  总步数: {state.global_step}")
        print(f"  总耗时: {self._format_time(total_time)}")

        if self._step_times:
            avg = sum(self._step_times) / len(self._step_times)
            print(f"  平均步耗时: {avg:.1f}s")

        if self._rewards:
            rewards_only = [r for _, r in self._rewards]
            print(f"\n  Reward 统计:")
            print(f"    初始: {rewards_only[0]:.4f}")
            print(f"    最终: {rewards_only[-1]:.4f}")
            print(f"    最高: {max(rewards_only):.4f}")
            print(f"    最低: {min(rewards_only):.4f}")
            print(f"    均值: {sum(rewards_only) / len(rewards_only):.4f}")
            change = rewards_only[-1] - rewards_only[0]
            print(f"    变化: {'+' if change >= 0 else ''}{change:.4f}")

        if self._losses:
            losses_only = [l for _, l in self._losses]
            print(f"\n  Loss 统计:")
            print(f"    初始: {losses_only[0]:.4f}")
            print(f"    最终: {losses_only[-1]:.4f}")
            print(f"    最低: {min(losses_only):.4f}")

        if self._milestones:
            print(f"\n  Eval 里程碑:")
            for m in self._milestones:
                parts = [f"    step {m['step']:>5d} ({self._format_time(m['elapsed'])})"]
                if "eval_reward" in m:
                    parts.append(f"reward={m['eval_reward']:.4f}")
                if "eval_loss" in m:
                    parts.append(f"loss={m['eval_loss']:.4f}")
                print("  ".join(parts))

        print(f"{'=' * 60}\n")

        # 保存报告到文件
        if self.report_path:
            report = {
                "total_steps": state.global_step,
                "total_time_seconds": round(total_time, 1),
                "avg_step_time": round(sum(self._step_times) / len(self._step_times), 2) if self._step_times else None,
                "rewards": [{"step": s, "value": round(v, 4)} for s, v in self._rewards],
                "losses": [{"step": s, "value": round(v, 4)} for s, v in self._losses],
                "milestones": self._milestones,
            }
            Path(self.report_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"  训练报告已保存: {self.report_path}")

    @staticmethod
    def _format_time(seconds: float) -> str:
        """格式化秒数为可读时间"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            m, s = divmod(int(seconds), 60)
            return f"{m}m{s}s"
        else:
            h, remainder = divmod(int(seconds), 3600)
            m, s = divmod(remainder, 60)
            return f"{h}h{m}m{s}s"
