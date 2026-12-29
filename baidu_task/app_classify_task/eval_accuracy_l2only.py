#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
只评测二级标签准确率的评测脚本
用法：
    python eval_accuracy_l2only.py \
        --gt app_cls_map_test.json \
        --pred output_app_cls_map_test_kimi_nolabel3.xlsx \
        --badcase-out badcases_l2only.xlsx
"""

import argparse
from collections import defaultdict
import openpyxl
from openpyxl import Workbook


def normalize_tag(tag: str) -> str:
    tag = (tag or "").strip()
    for suffix in ("类app", "类APP", "类App"):
        if tag.endswith(suffix):
            tag = tag[:-len(suffix)]
            break
    return tag


def safe_int(x):
    if x is None:
        return 0
    s = str(x).strip().replace(",", "")
    if not s:
        return 0
    try:
        return int(float(s))
    except Exception:
        return 0


def get_install_bucket(install_count: int) -> str:
    if install_count >= 20000:
        return ">=20000"
    elif install_count >= 10000:
        return "10000-19999"
    elif install_count >= 5000:
        return "5000-9999"
    elif install_count >= 3000:
        return "3000-4999"
    elif install_count >= 1000:
        return "1000-2999"
    elif install_count >= 100:
        return "100-999"
    elif install_count >= 50:
        return "50-99"
    else:
        return "0-49"


def load_ground_truth(gt_path: str) -> dict:
    """
    从标准答案文件加载 GT，返回 {app_name: 二级标签}
    支持 xlsx（极光示例sheet）和 json 两种格式
    """
    lower = gt_path.lower()

    if lower.endswith(".json"):
        import json
        with open(gt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 支持 list 或 dict 包裹
        if isinstance(data, dict):
            if "data" in data:
                data = data["data"]
            elif "records" in data:
                data = data["records"]
            else:
                data = [data]
        gt = {}
        for item in data:
            name = str(item.get("name", "")).strip()
            l2 = str(item.get("level2", "")).strip()
            if name and l2:
                gt[name] = l2
        return gt

    # xlsx
    wb = openpyxl.load_workbook(gt_path, read_only=True)

    sheet_name = None
    for sn in wb.sheetnames:
        low = sn.lower()
        if "示例" in sn or "app" in low:
            sheet_name = sn
            break

    if not sheet_name:
        raise ValueError(f"找不到 app 示例 sheet, 当前 sheets: {wb.sheetnames}")

    ws = wb[sheet_name]
    gt = {}

    for i, row in enumerate(ws.iter_rows(values_only=True), 1):
        if i == 1:
            continue
        if len(row) < 5 or not row[4]:
            continue

        l2 = str(row[2]).strip() if row[2] is not None else ""
        apps_str = str(row[4])

        apps_str = (
            apps_str.replace(",", "，")
            .replace("、", "，")
            .replace(";", "，")
            .replace("\n", "，")
        )

        for app_name in apps_str.split("，"):
            app_name = app_name.strip()
            if app_name:
                gt[app_name] = l2

    wb.close()
    return gt


def load_predictions(xlsx_path: str) -> dict:
    """
    从预测结果 xlsx 读取，只关心二级标签
    预测表格式：序号 | APP名称 | 安装量 | 一级标签 | 二级标签
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb[wb.sheetnames[0]]
    pred = {}

    rows = ws.iter_rows(values_only=True)

    try:
        header = next(rows)
    except StopIteration:
        wb.close()
        return pred

    header = [str(x).strip() if x is not None else "" for x in header]
    header_map = {name: idx for idx, name in enumerate(header) if name}

    for col in ["APP名称", "二级标签"]:
        if col not in header_map:
            raise ValueError(f"预测文件缺少必要列: {col}\n当前表头: {header}")

    name_idx = header_map["APP名称"]
    l2_idx = header_map["二级标签"]
    install_idx = header_map.get("安装量", None)

    for row in rows:
        if row is None or name_idx >= len(row):
            continue

        name = str(row[name_idx]).strip() if row[name_idx] is not None else ""
        if not name:
            continue

        l2 = str(row[l2_idx]).strip() if l2_idx < len(row) and row[l2_idx] is not None else ""
        install_count = safe_int(row[install_idx]) if install_idx is not None and install_idx < len(row) else 0

        pred[name] = {
            "l2": l2,
            "install_count": install_count,
        }

    wb.close()
    return pred


def export_badcases_to_xlsx(errors, unmatched, gt, pred, output_path="badcases_l2only.xlsx"):
    wb = Workbook()

    ws1 = wb.active
    ws1.title = "二级标签错误"
    ws1.append(["APP名称", "安装量", "安装量分桶", "标准二级", "预测二级"])

    errors_sorted = sorted(
        errors,
        key=lambda e: pred.get(e["app"], {}).get("install_count", 0),
        reverse=True
    )

    for e in errors_sorted:
        app = e["app"]
        gt_l2 = gt.get(app, "")
        pred_item = pred.get(app, {})
        pred_l2 = pred_item.get("l2", "")
        install_count = pred_item.get("install_count", 0)
        bucket = get_install_bucket(install_count)
        ws1.append([app, install_count, bucket, gt_l2, pred_l2])

    ws2 = wb.create_sheet("未匹配APP")
    ws2.append(["APP名称", "标准二级", "备注"])
    for app in unmatched:
        gt_l2 = gt.get(app, "")
        ws2.append([app, gt_l2, "GT存在但预测结果中未出现"])

    ws3 = wb.create_sheet("Pred多余APP")
    ws3.append(["APP名称", "安装量", "预测二级", "安装量分桶", "备注"])

    pred_extra = [a for a in pred if a not in gt]
    pred_extra_sorted = sorted(
        pred_extra,
        key=lambda a: pred.get(a, {}).get("install_count", 0),
        reverse=True
    )

    for app in pred_extra_sorted:
        pred_item = pred.get(app, {})
        install_count = pred_item.get("install_count", 0)
        ws3.append([
            app, install_count,
            pred_item.get("l2", ""),
            get_install_bucket(install_count),
            "预测结果里有，但GT样例中没有",
        ])

    wb.save(output_path)
    print(f"\n已导出 badcase 文件: {output_path}")
    print(f"  二级标签错误: {len(errors)} 条")
    print(f"  未匹配APP(GT有Pred无): {len(unmatched)} 条")
    print(f"  Pred多余APP(Pred有GT无): {len(pred_extra)} 条")


def evaluate_thresholds(matched_apps, gt, pred, thresholds=None):
    if thresholds is None:
        thresholds = [10000000, 1000000, 100000, 50000, 20000, 10000, 5000, 3000, 1000, 100, 50]

    print()
    print("=" * 90)
    print("按安装量阈值统计（install >= thresh）")
    print("=" * 90)
    print(f"{'阈值':<12} {'样本数':>8} {'安装量和':>14} {'二级准确率':>12} {'二级加权准确率':>14}")
    print("-" * 90)

    for thresh in thresholds:
        apps = [
            app for app in matched_apps
            if pred[app].get("install_count", 0) >= thresh
        ]

        total = len(apps)
        total_install = 0
        l2_correct = 0
        l2_correct_install = 0

        for app in apps:
            gt_l2 = gt[app]
            pred_l2 = pred[app]["l2"]
            install_count = pred[app].get("install_count", 0)

            total_install += install_count
            if gt_l2 == pred_l2:
                l2_correct += 1
                l2_correct_install += install_count

        l2_acc = l2_correct / total * 100 if total > 0 else 0
        l2_w_acc = l2_correct_install / total_install * 100 if total_install > 0 else 0

        print(
            f"{f'>={thresh}':<12} {total:>8} {total_install:>14} "
            f"{l2_acc:>11.2f}% {l2_w_acc:>13.2f}%"
        )


def evaluate(gt: dict, pred: dict, badcase_out: str = "badcases_l2only.xlsx"):
    matched_apps = [app_name for app_name in gt if app_name in pred]
    total = len(matched_apps)

    if total == 0:
        print("没有匹配到任何APP，无法评估")
        print(f"标准答案APP数: {len(gt)}")
        print(f"预测结果APP数: {len(pred)}")
        print(f"标准答案示例: {list(gt.keys())[:10]}")
        print(f"预测结果示例: {list(pred.keys())[:10]}")
        unmatched = list(gt.keys())
        export_badcases_to_xlsx([], unmatched, gt, pred, badcase_out)
        return

    l2_correct = 0
    total_install = 0
    l2_correct_install = 0

    l2_stats = defaultdict(lambda: {
        "total": 0,
        "l2_ok": 0,
        "install_total": 0,
        "install_l2_ok": 0,
    })

    errors = []

    for app_name in matched_apps:
        gt_l2 = gt[app_name]
        pred_item = pred[app_name]
        pred_l2 = pred_item["l2"]
        install_count = pred_item.get("install_count", 0)

        l2_ok = (gt_l2 == pred_l2)

        if l2_ok:
            l2_correct += 1
            l2_correct_install += install_count
        total_install += install_count

        s = l2_stats[gt_l2]
        s["total"] += 1
        s["install_total"] += install_count
        if l2_ok:
            s["l2_ok"] += 1
            s["install_l2_ok"] += install_count

        if not l2_ok:
            errors.append({"app": app_name})

    # ===== 汇总输出 =====
    print("=" * 90)
    print("二级标签评估结果")
    print("=" * 90)
    print(f"标准答案APP总数 : {len(gt)}")
    print(f"预测结果APP总数 : {len(pred)}")
    print(f"匹配到的APP数   : {total}")
    print(f"未匹配APP数     : {len(gt) - total} (标准答案中有但预测结果中没有)")
    print()

    print("[按APP个数统计]")
    print(f"二级标签准确率     : {l2_correct}/{total} = {l2_correct / total * 100:.2f}%")
    print()

    print("[按安装量加权统计]")
    print(f"匹配样本安装量总和 : {total_install}")
    if total_install > 0:
        print(f"二级标签加权准确率 : {l2_correct_install}/{total_install} = {l2_correct_install / total_install * 100:.2f}%")
    else:
        print("安装量总和为0，无法计算加权准确率")

    # ===== 分二级标签明细 =====
    print()
    print("-" * 90)
    print(f"{'二级标签':<16} {'样本数':>8} {'安装量':>14} {'二级准确率':>12} {'二级加权准确率':>14}")
    print("-" * 90)
    for l2 in sorted(l2_stats.keys()):
        s = l2_stats[l2]
        t = s["total"]
        inst = s["install_total"]
        l2_acc = s["l2_ok"] / t * 100 if t > 0 else 0
        l2_w_acc = s["install_l2_ok"] / inst * 100 if inst > 0 else 0
        print(f"{l2:<16} {t:>8} {inst:>14} {l2_acc:>11.2f}% {l2_w_acc:>13.2f}%")

    # ===== 按安装量阈值统计 =====
    evaluate_thresholds(
        matched_apps=matched_apps,
        gt=gt,
        pred=pred,
        thresholds=[10000000, 1000000, 100000, 50000, 20000, 10000, 5000, 3000, 1000, 100, 50]
    )

    # ===== 错误明细 =====
    if errors:
        print()
        print("-" * 90)
        print(f"高安装量二级分类错误TOP50（共 {len(errors)} 条）")
        print("-" * 90)
        print(f"{'APP名称':<25} {'安装量':>12} {'分桶':>10} {'标准二级':<16} {'预测二级':<16}")
        print("-" * 90)

        errors_sorted = sorted(
            errors,
            key=lambda e: pred.get(e["app"], {}).get("install_count", 0),
            reverse=True
        )

        for e in errors_sorted[:50]:
            app = e["app"]
            gt_l2 = gt[app]
            pred_l2 = pred[app]["l2"]
            install_count = pred[app].get("install_count", 0)
            bucket = get_install_bucket(install_count)
            print(f"{app:<25} {install_count:>12} {bucket:>10} {gt_l2:<16} {pred_l2:<16}")

        if len(errors) > 50:
            print(f"... 还有 {len(errors) - 50} 条错误未显示")

    unmatched = [a for a in gt if a not in pred]
    if unmatched:
        print()
        print(f"标准答案中未匹配到的APP（前20个）: {unmatched[:20]}")

    export_badcases_to_xlsx(errors, unmatched, gt, pred, badcase_out)


def main():
    parser = argparse.ArgumentParser(description="只评测二级标签准确率")
    parser.add_argument("--gt", required=True, help="标准答案文件（xlsx或json）")
    parser.add_argument("--pred", required=True, help="预测结果xlsx文件")
    parser.add_argument("--badcase-out", default="badcases_l2only.xlsx", help="badcase导出xlsx路径")
    args = parser.parse_args()

    gt = load_ground_truth(args.gt)
    print(f"加载标准答案: {len(gt)} 个APP")

    pred = load_predictions(args.pred)
    print(f"加载预测结果: {len(pred)} 个APP")

    evaluate(gt, pred, badcase_out=args.badcase_out)


if __name__ == "__main__":
    main()
