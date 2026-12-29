#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from collections import defaultdict
import openpyxl
from openpyxl import Workbook


def normalize_tag(tag: str) -> str:
    """去掉'类app'后缀"""
    tag = (tag or "").strip()
    for suffix in ("类app", "类APP", "类App"):
        if tag.endswith(suffix):
            tag = tag[:-len(suffix)]
            break
    return tag


def parse_top3_tags(top3_raw: str):
    """
    把 '支付结算,手机银行,投资理财' 这种字符串解析成 list
    自动兼容中英文逗号、顿号、分号、斜杠、空格等
    """
    s = (top3_raw or "").strip()
    if not s:
        return []

    for sep in ["\n", "、", "，", ";", "；", "|", "/", "\\"]:
        s = s.replace(sep, ",")

    parts = [normalize_tag(x.strip()) for x in s.split(",")]
    parts = [x for x in parts if x]

    # 去重并保持顺序
    seen = set()
    result = []
    for x in parts:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


def safe_int(x):
    """安全转 int，失败返回 0"""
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
    """仅用于 badcase 展示分桶"""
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


def load_ground_truth(xlsx_path: str) -> dict:
    """
    从极光xlsx的 app 示例 sheet 提取标准答案
    返回:
        {
            app_name: (二级标签, 三级标签短名)
        }
    """
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)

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
        l3_raw = str(row[3]).strip() if row[3] is not None else ""
        l3 = normalize_tag(l3_raw)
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
                gt[app_name] = (l2, l3)

    wb.close()
    return gt


def load_predictions(xlsx_path: str) -> dict:
    """
    从预测结果 xlsx 读取预测结果
    预测表格式：
        序号 | APP名称 | 安装量 | 一级标签 | 二级标签 | 三级标签 | 三级标签TOP3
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

    required_cols = ["APP名称", "安装量", "二级标签", "三级标签"]
    for col in required_cols:
        if col not in header_map:
            raise ValueError(
                f"预测文件缺少必要列: {col}\n"
                f"当前表头: {header}"
            )

    # TOP3列可选
    top3_idx = header_map.get("三级标签TOP3", None)

    for row in rows:
        if row is None:
            continue

        name_idx = header_map["APP名称"]
        install_idx = header_map["安装量"]
        l2_idx = header_map["二级标签"]
        l3_idx = header_map["三级标签"]

        if name_idx >= len(row):
            continue

        name = str(row[name_idx]).strip() if row[name_idx] is not None else ""
        if not name:
            continue

        install_count = safe_int(row[install_idx]) if install_idx < len(row) else 0
        l2 = str(row[l2_idx]).strip() if l2_idx < len(row) and row[l2_idx] is not None else ""
        l3_raw = str(row[l3_idx]).strip() if l3_idx < len(row) and row[l3_idx] is not None else ""
        l3 = normalize_tag(l3_raw)

        top3_raw = ""
        if top3_idx is not None and top3_idx < len(row) and row[top3_idx] is not None:
            top3_raw = str(row[top3_idx]).strip()
        l3_top3 = parse_top3_tags(top3_raw)

        pred[name] = {
            "l2": l2,
            "l3": l3,
            "l3_top3": l3_top3,
            "l3_top3_raw": top3_raw,
            "install_count": install_count,
        }

    wb.close()
    return pred


def export_badcases_to_xlsx(errors, unmatched, gt, pred, output_path="badcases.xlsx"):
    wb = Workbook()

    ws1 = wb.active
    ws1.title = "分类错误"
    ws1.append([
        "APP名称", "安装量",
        "标准二级", "标准三级",
        "预测二级", "预测三级", "预测三级TOP3",
        "错误类型", "安装量分桶"
    ])

    errors_sorted = sorted(
        errors,
        key=lambda e: pred.get(e["app"], {}).get("install_count", 0),
        reverse=True
    )

    for e in errors_sorted:
        app = e["app"]
        gt_l2, gt_l3 = gt.get(app, ("", ""))
        pred_item = pred.get(app, {})
        pred_l2 = pred_item.get("l2", "")
        pred_l3 = pred_item.get("l3", "")
        pred_l3_top3 = pred_item.get("l3_top3_raw", "")
        install_count = pred_item.get("install_count", 0)
        bucket = get_install_bucket(install_count)

        if not e["l2_ok"]:
            err_type = "二级错"
        elif not e["l3_ok"]:
            if e["l3_top3_ok"]:
                err_type = "三级Top1错但Top3命中"
            else:
                err_type = "三级Top3也错"
        else:
            err_type = ""

        ws1.append([
            app, install_count,
            gt_l2, gt_l3,
            pred_l2, pred_l3, pred_l3_top3,
            err_type, bucket
        ])

    ws2 = wb.create_sheet("未匹配APP")
    ws2.append(["APP名称", "标准二级", "标准三级", "备注"])
    for app in unmatched:
        gt_l2, gt_l3 = gt.get(app, ("", ""))
        ws2.append([app, gt_l2, gt_l3, "GT存在但预测结果中未出现"])

    ws3 = wb.create_sheet("Pred多余APP")
    ws3.append(["APP名称", "安装量", "预测二级", "预测三级", "预测三级TOP3", "备注", "安装量分桶"])

    pred_extra = [a for a in pred.keys() if a not in gt]
    pred_extra_sorted = sorted(
        pred_extra,
        key=lambda a: pred.get(a, {}).get("install_count", 0),
        reverse=True
    )

    for app in pred_extra_sorted:
        pred_item = pred.get(app, {})
        install_count = pred_item.get("install_count", 0)
        ws3.append([
            app,
            install_count,
            pred_item.get("l2", ""),
            pred_item.get("l3", ""),
            pred_item.get("l3_top3_raw", ""),
            "预测结果里有，但GT样例中没有",
            get_install_bucket(install_count)
        ])

    wb.save(output_path)

    print(f"\n已导出 badcase 文件: {output_path}")
    print(f"  分类错误: {len(errors)} 条")
    print(f"  未匹配APP(GT有Pred无): {len(unmatched)} 条")
    print(f"  Pred多余APP(Pred有GT无): {len(pred_extra)} 条")


def evaluate_thresholds(matched_apps, gt, pred, thresholds=None):
    """
    统计 install >= thresh 的整体准确率
    """
    if thresholds is None:
        thresholds = [10000000, 1000000, 100000, 50000, 20000, 10000, 5000, 3000, 1000, 100, 50]

    print()
    print("=" * 120)
    print("按安装量阈值统计（install >= thresh）")
    print("=" * 120)
    print(f"{'阈值':<12} {'样本数':>8} {'安装量和':>14} {'二级准确率':>12} {'三级Top1':>12} {'三级Top3':>12} {'双正确率':>12} {'三级Top1加权':>14} {'三级Top3加权':>14}")
    print("-" * 120)

    for thresh in thresholds:
        apps = [
            app for app in matched_apps
            if pred[app].get("install_count", 0) >= thresh
        ]

        total = len(apps)
        total_install = 0
        l2_correct = 0
        l3_correct = 0
        l3_top3_correct = 0
        both_correct = 0
        l3_correct_install = 0
        l3_top3_correct_install = 0

        for app in apps:
            gt_l2, gt_l3 = gt[app]
            pred_item = pred[app]
            pred_l2 = pred_item["l2"]
            pred_l3 = pred_item["l3"]
            pred_l3_top3 = pred_item.get("l3_top3", [])
            install_count = pred_item.get("install_count", 0)

            l2_ok = (gt_l2 == pred_l2)
            l3_ok = (gt_l3 == pred_l3)
            l3_top3_ok = (gt_l3 in pred_l3_top3)

            total_install += install_count
            if l2_ok:
                l2_correct += 1
            if l3_ok:
                l3_correct += 1
                l3_correct_install += install_count
            if l3_top3_ok:
                l3_top3_correct += 1
                l3_top3_correct_install += install_count
            if l2_ok and l3_ok:
                both_correct += 1

        l2_acc = l2_correct / total * 100 if total > 0 else 0
        l3_acc = l3_correct / total * 100 if total > 0 else 0
        l3_top3_acc = l3_top3_correct / total * 100 if total > 0 else 0
        both_acc = both_correct / total * 100 if total > 0 else 0
        l3_w_acc = l3_correct_install / total_install * 100 if total_install > 0 else 0
        l3_top3_w_acc = l3_top3_correct_install / total_install * 100 if total_install > 0 else 0

        print(
            f"{f'>={thresh}':<12} {total:>8} {total_install:>14} "
            f"{l2_acc:>11.2f}% {l3_acc:>11.2f}% {l3_top3_acc:>11.2f}% "
            f"{both_acc:>11.2f}% {l3_w_acc:>13.2f}% {l3_top3_w_acc:>13.2f}%"
        )


def evaluate(gt: dict, pred: dict, badcase_out: str = "badcases.xlsx"):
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
    l3_correct = 0
    l3_top3_correct = 0
    both_correct = 0

    total_install = 0
    l2_correct_install = 0
    l3_correct_install = 0
    l3_top3_correct_install = 0
    both_correct_install = 0

    l2_stats = defaultdict(lambda: {
        "total": 0,
        "l2_ok": 0,
        "l3_ok": 0,
        "l3_top3_ok": 0,
        "both_ok": 0,
        "install_total": 0,
        "install_l2_ok": 0,
        "install_l3_ok": 0,
        "install_l3_top3_ok": 0,
        "install_both_ok": 0,
    })

    errors = []

    for app_name in matched_apps:
        gt_l2, gt_l3 = gt[app_name]
        pred_item = pred[app_name]
        pred_l2 = pred_item["l2"]
        pred_l3 = pred_item["l3"]
        pred_l3_top3 = pred_item.get("l3_top3", [])
        install_count = pred_item.get("install_count", 0)

        l2_ok = (gt_l2 == pred_l2)
        l3_ok = (gt_l3 == pred_l3)
        l3_top3_ok = (gt_l3 in pred_l3_top3)

        if l2_ok:
            l2_correct += 1
        if l3_ok:
            l3_correct += 1
        if l3_top3_ok:
            l3_top3_correct += 1
        if l2_ok and l3_ok:
            both_correct += 1

        total_install += install_count
        if l2_ok:
            l2_correct_install += install_count
        if l3_ok:
            l3_correct_install += install_count
        if l3_top3_ok:
            l3_top3_correct_install += install_count
        if l2_ok and l3_ok:
            both_correct_install += install_count

        s = l2_stats[gt_l2]
        s["total"] += 1
        s["install_total"] += install_count
        if l2_ok:
            s["l2_ok"] += 1
            s["install_l2_ok"] += install_count
        if l3_ok:
            s["l3_ok"] += 1
            s["install_l3_ok"] += install_count
        if l3_top3_ok:
            s["l3_top3_ok"] += 1
            s["install_l3_top3_ok"] += install_count
        if l2_ok and l3_ok:
            s["both_ok"] += 1
            s["install_both_ok"] += install_count

        if not l2_ok or not l3_ok:
            errors.append({
                "app": app_name,
                "l2_ok": l2_ok,
                "l3_ok": l3_ok,
                "l3_top3_ok": l3_top3_ok,
            })

    print("=" * 120)
    print("评估结果")
    print("=" * 120)
    print(f"标准答案APP总数 : {len(gt)}")
    print(f"预测结果APP总数 : {len(pred)}")
    print(f"匹配到的APP数   : {total}")
    print(f"未匹配APP数     : {len(gt) - total} (标准答案中有但预测结果中没有)")
    print()

    print("[按APP个数统计]")
    print(f"二级标签准确率     : {l2_correct}/{total} = {l2_correct / total * 100:.2f}%")
    print(f"三级标签Top1准确率 : {l3_correct}/{total} = {l3_correct / total * 100:.2f}%")
    print(f"三级标签Top3准确率 : {l3_top3_correct}/{total} = {l3_top3_correct / total * 100:.2f}%")
    print(f"二级+三级都正确    : {both_correct}/{total} = {both_correct / total * 100:.2f}%")
    print()

    print("[按安装量加权统计]")
    print(f"匹配样本安装量总和 : {total_install}")
    if total_install > 0:
        print(f"二级标签加权准确率     : {l2_correct_install}/{total_install} = {l2_correct_install / total_install * 100:.2f}%")
        print(f"三级标签Top1加权准确率 : {l3_correct_install}/{total_install} = {l3_correct_install / total_install * 100:.2f}%")
        print(f"三级标签Top3加权准确率 : {l3_top3_correct_install}/{total_install} = {l3_top3_correct_install / total_install * 100:.2f}%")
        print(f"二级+三级加权正确率    : {both_correct_install}/{total_install} = {both_correct_install / total_install * 100:.2f}%")
    else:
        print("安装量总和为0，无法计算加权准确率")

    print()
    print("-" * 140)
    print(f"{'二级标签':<16} {'样本数':>8} {'安装量':>14} {'二级准确率':>12} {'三级Top1':>12} {'三级Top3':>12} {'二级加权':>12} {'三级Top1加权':>14} {'三级Top3加权':>14}")
    print("-" * 140)
    for l2 in sorted(l2_stats.keys()):
        s = l2_stats[l2]
        t = s["total"]
        install_total_l2 = s["install_total"]

        l2_acc = s["l2_ok"] / t * 100 if t > 0 else 0
        l3_acc = s["l3_ok"] / t * 100 if t > 0 else 0
        l3_top3_acc = s["l3_top3_ok"] / t * 100 if t > 0 else 0
        l2_w_acc = s["install_l2_ok"] / install_total_l2 * 100 if install_total_l2 > 0 else 0
        l3_w_acc = s["install_l3_ok"] / install_total_l2 * 100 if install_total_l2 > 0 else 0
        l3_top3_w_acc = s["install_l3_top3_ok"] / install_total_l2 * 100 if install_total_l2 > 0 else 0

        print(
            f"{l2:<16} {t:>8} {install_total_l2:>14} "
            f"{l2_acc:>11.2f}% {l3_acc:>11.2f}% {l3_top3_acc:>11.2f}% "
            f"{l2_w_acc:>11.2f}% {l3_w_acc:>13.2f}% {l3_top3_w_acc:>13.2f}%"
        )

    evaluate_thresholds(
        matched_apps=matched_apps,
        gt=gt,
        pred=pred,
        thresholds=[10000000, 1000000, 100000, 50000, 20000, 10000, 5000, 3000, 1000, 100, 50]
    )

    if errors:
        print()
        print("-" * 140)
        print(f"高安装量分类错误TOP50（共 {len(errors)} 条）")
        print("-" * 140)
        print(f"{'APP名称':<25} {'安装量':>12} {'分桶':>10} {'标准答案':<30} {'预测Top1':<30} {'预测Top3':<35} {'错误类型'}")
        print("-" * 140)

        errors_sorted = sorted(
            errors,
            key=lambda e: pred.get(e["app"], {}).get("install_count", 0),
            reverse=True
        )

        for e in errors_sorted[:50]:
            app = e["app"]
            gt_l2, gt_l3 = gt[app]
            pred_item = pred[app]
            pred_l2, pred_l3 = pred_item["l2"], pred_item["l3"]
            pred_l3_top3_raw = pred_item.get("l3_top3_raw", "")
            install_count = pred_item.get("install_count", 0)
            bucket = get_install_bucket(install_count)

            if not e["l2_ok"]:
                err_type = "二级错"
            elif e["l3_top3_ok"]:
                err_type = "三级Top1错但Top3命中"
            else:
                err_type = "三级Top3也错"

            print(
                f"{app:<25} {install_count:>12} {bucket:>10} "
                f"{f'{gt_l2} / {gt_l3}':<30} "
                f"{f'{pred_l2} / {pred_l3}':<30} "
                f"{pred_l3_top3_raw:<35} "
                f"{err_type}"
            )

        if len(errors) > 50:
            print(f"... 还有 {len(errors) - 50} 条错误未显示")

    unmatched = [a for a in gt if a not in pred]
    if unmatched:
        print()
        print(f"标准答案中未匹配到的APP（前20个）: {unmatched[:20]}")

    export_badcases_to_xlsx(errors, unmatched, gt, pred, badcase_out)


def main():
    parser = argparse.ArgumentParser(description="评估APP分类准确率，并导出badcase")
    parser.add_argument("--gt", required=True, help="极光xlsx标准答案文件")
    parser.add_argument("--pred", required=True, help="预测结果xlsx文件")
    parser.add_argument("--badcase-out", default="badcases.xlsx", help="badcase导出xlsx路径")
    args = parser.parse_args()

    gt = load_ground_truth(args.gt)
    print(f"加载标准答案: {len(gt)} 个APP")

    pred = load_predictions(args.pred)
    print(f"加载预测结果: {len(pred)} 个APP")

    evaluate(gt, pred, badcase_out=args.badcase_out)


if __name__ == "__main__":
    main()