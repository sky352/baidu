#!/usr/bin/env python
"""Analyze test-retest stability of sample-mean Delta Q labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_FIELDS = [
    ("delta_q_em", "Delta Q (EM mean)"),
    ("delta_q_score", "Delta Q (EM-primary score mean)"),
    ("continue_value_sample_mean", "Continue Value (sample mean)"),
    ("continue_value", "Continue Value (legacy majority)"),
]


def resolve_jsonl_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_dir():
        candidate = path / "counterfactual_results.jsonl"
        if candidate.exists():
            return candidate
    return path


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def node_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["trajectory_id"]), int(row["step_idx"])


def rankdata(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return float("nan")
    return num / (denx * deny)


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    return pearson(rankdata(xs), rankdata(ys))


def sign(v: float, eps: float = 1e-9) -> int:
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def rmse(xs: list[float], ys: list[float]) -> float:
    if not xs:
        return float("nan")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(xs, ys)) / len(xs))


def mean_abs_diff(xs: list[float], ys: list[float]) -> float:
    if not xs:
        return float("nan")
    return sum(abs(x - y) for x, y in zip(xs, ys)) / len(xs)


def distribution_counts(values: list[float], precision: int = 6) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = f"{round(value, precision):.{precision}f}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: float(item[0])))


def paired_field_metrics(xs: list[float], ys: list[float], zero_band: float) -> dict[str, Any]:
    same_sign = [int(sign(x) == sign(y)) for x, y in zip(xs, ys)]
    exact_match = [int(abs(x - y) <= 1e-9) for x, y in zip(xs, ys)]
    away_from_zero = [
        i for i, (x, y) in enumerate(zip(xs, ys))
        if abs(x) > zero_band and abs(y) > zero_band
    ]
    same_sign_away = [same_sign[i] for i in away_from_zero]

    return {
        "pearson": pearson(xs, ys),
        "spearman": spearman(xs, ys),
        "rmse": rmse(xs, ys),
        "mean_abs_diff": mean_abs_diff(xs, ys),
        "sign_agreement": sum(same_sign) / len(same_sign) if same_sign else float("nan"),
        "exact_match_rate": sum(exact_match) / len(exact_match) if exact_match else float("nan"),
        "run_a_mean": mean(xs) if xs else float("nan"),
        "run_b_mean": mean(ys) if ys else float("nan"),
        "run_a_near_zero_rate": sum(int(abs(x) <= zero_band) for x in xs) / len(xs) if xs else float("nan"),
        "run_b_near_zero_rate": sum(int(abs(y) <= zero_band) for y in ys) / len(ys) if ys else float("nan"),
        "both_near_zero_rate": (
            sum(int(abs(x) <= zero_band and abs(y) <= zero_band) for x, y in zip(xs, ys)) / len(xs)
            if xs else float("nan")
        ),
        "sign_agreement_away_from_zero": (
            sum(same_sign_away) / len(same_sign_away) if same_sign_away else float("nan")
        ),
        "paired_count_away_from_zero": len(away_from_zero),
    }


def scatter_svg(
    xs: list[float],
    ys: list[float],
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 900,
    height: int = 640,
) -> None:
    margin_left = 90
    margin_right = 40
    margin_top = 40
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    lo = min(x_min, y_min)
    hi = max(x_max, y_max)
    if lo == hi:
        lo -= 1.0
        hi += 1.0
    pad = 0.08 * (hi - lo)
    lo -= pad
    hi += pad

    def x_to_px(x: float) -> float:
        return margin_left + (x - lo) / (hi - lo) * plot_w

    def y_to_px(y: float) -> float:
        return margin_top + plot_h - (y - lo) / (hi - lo) * plot_h

    points_svg = []
    for x, y in zip(xs, ys):
        points_svg.append(
            f'<circle cx="{x_to_px(x):.2f}" cy="{y_to_px(y):.2f}" r="4.2" fill="#165a72" fill-opacity="0.72" />'
        )

    tick_svg = []
    ticks = 6
    for i in range(ticks + 1):
        value = lo + i * (hi - lo) / ticks
        x_pos = x_to_px(value)
        y_pos = y_to_px(value)
        tick_svg.append(
            f'<line x1="{x_pos:.2f}" y1="{margin_top + plot_h:.2f}" x2="{x_pos:.2f}" y2="{margin_top + plot_h + 6:.2f}" stroke="#222" />'
        )
        tick_svg.append(
            f'<text x="{x_pos:.2f}" y="{margin_top + plot_h + 24:.2f}" text-anchor="middle" font-size="13" fill="#222">{value:.2f}</text>'
        )
        tick_svg.append(
            f'<line x1="{margin_left - 6:.2f}" y1="{y_pos:.2f}" x2="{margin_left:.2f}" y2="{y_pos:.2f}" stroke="#222" />'
        )
        tick_svg.append(
            f'<text x="{margin_left - 12:.2f}" y="{y_pos + 4:.2f}" text-anchor="end" font-size="13" fill="#222">{value:.2f}</text>'
        )

    zero_lines = []
    if lo < 0 < hi:
        zero_lines.append(
            f'<line x1="{x_to_px(0.0):.2f}" y1="{margin_top:.2f}" x2="{x_to_px(0.0):.2f}" y2="{margin_top + plot_h:.2f}" stroke="#999" stroke-dasharray="6,4" />'
        )
        zero_lines.append(
            f'<line x1="{margin_left:.2f}" y1="{y_to_px(0.0):.2f}" x2="{margin_left + plot_w:.2f}" y2="{y_to_px(0.0):.2f}" stroke="#999" stroke-dasharray="6,4" />'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="{width}" height="{height}" fill="#ffffff" />
  <text x="{width/2:.1f}" y="26" text-anchor="middle" font-size="20" fill="#111" font-weight="600">{title}</text>
  <rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#dddddd" />
  {''.join(zero_lines)}
  <line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#222" />
  <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#222" />
  <line x1="{x_to_px(lo):.2f}" y1="{y_to_px(lo):.2f}" x2="{x_to_px(hi):.2f}" y2="{y_to_px(hi):.2f}" stroke="#c0392b" stroke-width="2.5" />
  {''.join(tick_svg)}
  {''.join(points_svg)}
  <text x="{margin_left + plot_w/2:.2f}" y="{height - 24}" text-anchor="middle" font-size="16" fill="#111">{x_label}</text>
  <text transform="translate(24 {margin_top + plot_h/2:.2f}) rotate(-90)" text-anchor="middle" font-size="16" fill="#111">{y_label}</text>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def build_assessment(field_metrics: dict[str, Any] | None) -> str:
    if not field_metrics:
        return "缺少 `delta_q_em` 字段，无法判断 ΔQ 本身的稳定性。"

    pear = field_metrics["pearson"]
    near_zero = field_metrics["both_near_zero_rate"]
    away_sign = field_metrics["sign_agreement_away_from_zero"]

    if math.isnan(pear):
        return "有效样本不足，当前无法估计 test-retest correlation。"
    if pear < 0.5:
        return (
            "`delta_q_em` 的 test-retest correlation 低于 0.5，标签稳定性不足。"
            "在这种情况下，直接拟合 continue-value 很可能主要是在拟合采样噪声。"
        )
    if near_zero >= 0.5 and (math.isnan(away_sign) or away_sign < 0.8):
        return (
            "大量节点落在近零区间，且离开近零区后符号一致率仍不高。"
            "这说明当前 ΔQ 虽有部分信号，但边界样本噪声仍然很重，应优先做去噪或扩大 N。"
        )
    return (
        "当前 `delta_q_em` 具有可用的重复测量稳定性。"
        "下一步可以把重点转到近零区间样本筛选、分层采样和更稳健的标签加权上。"
    )


def build_report(
    run_a_path: Path,
    run_b_path: Path,
    overlap: int,
    only_a: int,
    only_b: int,
    zero_band: float,
    metrics_by_field: dict[str, dict[str, Any]],
    distributions: dict[str, dict[str, dict[str, int]]],
    assessment: str,
    out_path: Path,
) -> None:
    lines = [
        "# Delta-Q Stability Analysis",
        "",
        "## Setup",
        "",
        f"- Run A: `{run_a_path}`",
        f"- Run B: `{run_b_path}`",
        f"- Overlap nodes: {overlap}",
        f"- Only in run A: {only_a}",
        f"- Only in run B: {only_b}",
        f"- Near-zero band: ±{zero_band:.3f}",
        "",
        "## Paired Metrics",
        "",
        "| Field | Pearson | Spearman | Sign Agreement | Exact Match | RMSE | Mean Abs Diff | Near-Zero Both | Away-From-Zero Sign Agreement |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for field_name, field_metrics in metrics_by_field.items():
        lines.append(
            f"| {field_name} | "
            f"{field_metrics['pearson']:.4f} | "
            f"{field_metrics['spearman']:.4f} | "
            f"{field_metrics['sign_agreement']:.4f} | "
            f"{field_metrics['exact_match_rate']:.4f} | "
            f"{field_metrics['rmse']:.4f} | "
            f"{field_metrics['mean_abs_diff']:.4f} | "
            f"{field_metrics['both_near_zero_rate']:.4f} | "
            f"{field_metrics['sign_agreement_away_from_zero']:.4f} |"
        )

    delta_q_dist = distributions.get("delta_q_em")
    if delta_q_dist:
        lines.extend(
            [
                "",
                "## Delta Q Distribution",
                "",
                "| Delta Q (EM mean) | Run A Count | Run B Count |",
                "|---|---:|---:|",
            ]
        )
        keys = sorted(
            set(delta_q_dist["run_a"].keys()) | set(delta_q_dist["run_b"].keys()),
            key=float,
        )
        for key in keys:
            lines.append(
                f"| {key} | {delta_q_dist['run_a'].get(key, 0)} | {delta_q_dist['run_b'].get(key, 0)} |"
            )

    lines.extend(["", "## Assessment", "", assessment, ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Delta-Q test-retest stability")
    parser.add_argument("--run_a", type=str, required=True, help="JSONL file or run directory")
    parser.add_argument("--run_b", type=str, required=True, help="JSONL file or run directory")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--zero_band", type=float, default=0.125)
    args = parser.parse_args()

    run_a_path = resolve_jsonl_path(args.run_a)
    run_b_path = resolve_jsonl_path(args.run_b)
    output_dir = Path(args.output_dir) if args.output_dir else run_a_path.parent / "deltaq_stability"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_a_rows = load_rows(run_a_path)
    run_b_rows = load_rows(run_b_path)
    run_a_by_key = {node_key(row): row for row in run_a_rows}
    run_b_by_key = {node_key(row): row for row in run_b_rows}

    overlap_keys = sorted(set(run_a_by_key) & set(run_b_by_key))
    only_a = len(run_a_by_key) - len(overlap_keys)
    only_b = len(run_b_by_key) - len(overlap_keys)
    paired_rows = [(run_a_by_key[key], run_b_by_key[key]) for key in overlap_keys]

    if not paired_rows:
        raise ValueError("No overlapping nodes between the two runs.")

    metrics_by_field: dict[str, dict[str, Any]] = {}
    distributions: dict[str, dict[str, dict[str, int]]] = {}

    for field_name, display_name in DEFAULT_FIELDS:
        if not all(field_name in row_a and field_name in row_b for row_a, row_b in paired_rows):
            continue
        xs = [float(row_a[field_name]) for row_a, _ in paired_rows]
        ys = [float(row_b[field_name]) for _, row_b in paired_rows]
        metrics = paired_field_metrics(xs, ys, args.zero_band)
        metrics["display_name"] = display_name
        metrics["n"] = len(xs)
        metrics_by_field[field_name] = metrics
        if field_name == "delta_q_em":
            distributions[field_name] = {
                "run_a": distribution_counts(xs),
                "run_b": distribution_counts(ys),
            }
            scatter_svg(
                xs=xs,
                ys=ys,
                out_path=output_dir / "delta_q_em_test_retest_scatter.svg",
                title="Delta Q EM Test-Retest",
                x_label="Run A delta_q_em",
                y_label="Run B delta_q_em",
            )

    assessment = build_assessment(metrics_by_field.get("delta_q_em"))
    summary = {
        "run_a": str(run_a_path),
        "run_b": str(run_b_path),
        "overlap_nodes": len(overlap_keys),
        "only_in_run_a": only_a,
        "only_in_run_b": only_b,
        "zero_band": args.zero_band,
        "field_metrics": metrics_by_field,
        "distributions": distributions,
        "assessment": assessment,
    }

    (output_dir / "deltaq_stability_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    build_report(
        run_a_path=run_a_path,
        run_b_path=run_b_path,
        overlap=len(overlap_keys),
        only_a=only_a,
        only_b=only_b,
        zero_band=args.zero_band,
        metrics_by_field=metrics_by_field,
        distributions=distributions,
        assessment=assessment,
        out_path=output_dir / "deltaq_stability_report.md",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved stability analysis to {output_dir}")


if __name__ == "__main__":
    main()
