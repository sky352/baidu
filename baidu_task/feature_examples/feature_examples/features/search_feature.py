"""
搜索特征处理器

主要功能：
- create_count_time_feature: 计算指定字段按时间维度统计特征（支持独立/累计、比例计算）
- create_count_cover_feature: 计算指定字段在不同时间桶中的覆盖特征（支持覆盖数/最长连续/最近触发，支持按全量类别或分类别计算）
- create_count_stats_feature: 计算指定字段在时间序列上的分布统计特征（均值、波动、峰值等）
- create_diversity_feature: 计算指定字段的多样性特征（数目、熵、最主要key及其占比）
- create_trend_feature: 计算指定字段的趋势特征（搜索次数增长率、类别数相对增长率）
"""
from __future__ import annotations

import json
from datetime import datetime
from collections import Counter
from typing import Literal

import numpy as np
import polars as pl

from loguru import logger


def load_json(filename):
    """
    Read json file
    """
    try:
        with open(filename, 'rb') as f:
            data = json.loads(f.read())
        return data
    except Exception as e:
        logger.error('Read JsonFile={} failed, err_msg={}'.format(filename, e))
        return None


def _get_bucket_config(time_type: Literal['d', 'w', 'h']):
    """
    获取时间桶配置：桶大小和索引函数

    Args:
        time_type: 时间类型 ('d'=天, 'w'=星期, 'h'=小时)

    Returns:
        tuple: (bucket_size, get_bucket_func)
    """
    if time_type == 'd':
        return 31, lambda item: item['du']
    elif time_type == 'w':
        return 7, lambda item: datetime.fromtimestamp(item["ts"]).weekday()
    elif time_type == 'h':
        return 24, lambda item: datetime.fromtimestamp(item["ts"]).hour
    else:
        raise ValueError(f"Invalid time_type: {time_type}")


def create_count_time_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    time_range,
    key_type: Literal['cls', 'all'] = 'cls',
    time_type: Literal['d', 'w', 'h'] = 'd',
    count_type: Literal['sep', 'acc'] = 'sep',
    norm_type: Literal['kr', 'tr', 'nr'] = 'nr'
):
    """
    计算指定字段的按时间维度统计特征（支持独立/累计、比例计算）

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        time_range: 时间范围列表，如 [0, 3, 7, 14, 31]
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        count_type: 统计模式
            - 'sep': 独立时间段，计算 [si, ei)
            - 'acc': 累计时间段，计算 [0, ei)
        norm_type: 比例计算维度
            - 'kr': key ratio，计算当前 key 在时间段内占所有 key 的比例
            - 'tr': total ratio，计算当前时间段占该 key 总量的比例
            - 'nr': no ratio，不计算比例，输出原始计数

    Returns:
        dict: 特征映射表，特征名格式为 {count_key}_{count_type}_{norm_type}_{time_type}_{si}-{ei}_{v}

    Examples:
        # 按天独立统计，计算 key 比例
        sep_range = [0, 3, 7, 14, 31]
        feat = create_count_time_feature(
            user_id, search_values, enum_values, 'query_type', sep_range, 'cls', 'd', 'sep', 'kr')

        # 按小时累计统计，原始计数
        acc_range = [5, 12, 18, 24]
        feat = create_count_time_feature(
            user_id, search_values, enum_values, 'query_type', acc_range, 'all', 'h', 'acc', 'nr')
    """
    # 防止除零的小常数
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)

    # 按时间桶统计各枚举值的频次
    key_counts = {v: [0] * bucket_size for v in enum_values}
    has_all = True if 'whole' in enum_set else False
    total_counts = [0] * bucket_size

    for item in count_infos:
        # 统一字段值格式：去除连字符和首尾空格
        key_value = item[count_key].replace('-', '').strip()
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            if key_value in enum_set:
                key_counts[key_value][bucket] += 1
                total_counts[bucket] += 1
            if has_all:
                key_counts['whole'][bucket] += 1

    feat_map = {'mobile_md5': id_value}

    # 'all' 类型只需遍历一次，'cls' 类型需遍历所有枚举值
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts

        for jdx in range(len(time_range) - 1):
            si = time_range[jdx] if count_type == 'sep' else 0
            ei = time_range[jdx + 1]

            curv = float(sum(counts[si:ei]))

            # 根据比例类型选择分母
            if norm_type == 'kr':
                # key ratio: 当前 key 占时间段内所有 key 的比例
                sumv = sum(total_counts[si:ei]) + EPSILON
            elif norm_type == 'tr':
                # total ratio: 当前时间段占该 key 总量的比例
                sumv = sum(counts) + EPSILON
            else:
                # no ratio: 不计算比例
                sumv = 1.0

            if key_type == 'cls':
                feat_name = f'{count_key}_{count_type}_{norm_type}_{time_type}_{si}-{ei}_{key_value}'
            else:
                feat_name = f'{count_key}_{count_type}_{norm_type}_{time_type}_{si}-{ei}_all'

            feat_map[feat_name] = curv / sumv

    return feat_map


def create_count_cover_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    key_type: Literal['cls', 'all'] = 'cls',
    time_type: Literal['d', 'w', 'h'] = 'd',
    count_type: Literal['intv', 'maxc', 'last'] = 'intv',
    norm_type: Literal['nr', 'tr', 'kr'] = 'nr'
):
    """
    计算指定字段在不同时间桶中的覆盖特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        count_type: 统计模式
            - 'intv': 覆盖数，统计非零桶的数量
            - 'maxc': 最长连续，统计连续非零桶的最大长度
            - 'last': 最近触发，统计第一个非零桶的索引（无触发返回 bucket_size）
        norm_type: 比例计算维度
            - 'nr': no ratio，不计算比例，输出原始计数
            - 'tr': time ratio，计算覆盖特征占总时间段的比例（如 7天/30天）
            - 'kr': key ratio，计算当前 key 占所有 key 的比例

    Returns:
        dict: 特征映射表，特征名格式为 {count_key}_{count_type}_{norm_type}_{time_type}_{v}

    Examples:
        # 按类别计算覆盖天数比例（如 7/30）
        feat = create_count_cover_feature(user_id, search_values, enum_values, 'query_type', 'cls', 'd', 'intv', 'tr')

        # 按全量计算覆盖天数原始值
        feat = create_count_cover_feature(user_id, search_values, enum_values, 'query_type', 'all', 'd', 'intv', 'nr')
    """
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)
    has_all = True if 'whole' in enum_set else False

    # 按时间桶统计各枚举值的频次
    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size  # 全量统计

    for item in count_infos:
        # 统一字段值格式：去除连字符和首尾空格
        key_value = item[count_key].replace('-', '').strip()
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            if key_value in enum_set:
                key_counts[key_value][bucket] += 1
                total_counts[bucket] += 1
            if has_all:
                key_counts['whole'][bucket] += 1

    # 提前选择计算函数，避免循环内重复判断
    if count_type == 'intv':
        # interval: 统计非零桶的数量
        calc_fn = lambda counts: sum(1 for c in counts if c)
    elif count_type == 'maxc':
        # max consecutive: 统计连续非零桶的最大长度
        def calc_fn(counts):
            mask = np.array(counts, dtype=bool)
            if not mask.any():
                return 0
            # 计算差值：1表示开始，-1表示结束
            diff = np.diff(np.concatenate(([False], mask, [False])))
            # 找到开始和结束位置，reshape为 (n, 2)，每行是 [start, end)
            changes = np.where(diff != 0)[0].reshape(-1, 2)
            return np.max(changes[:, 1] - changes[:, 0]) if len(changes) > 0 else 0
    elif count_type == 'last':
        # last: 统计第一个非零桶的索引
        def calc_fn(counts):
            mask = np.array(counts, dtype=bool)
            return np.flatnonzero(mask)[0] if mask.any() else bucket_size
    else:
        raise ValueError(f"Invalid count_type: {count_type}")

    feat_map = {'mobile_md5': id_value}

    # 'all' 类型只需遍历一次，'cls' 类型需遍历所有枚举值
    values_to_process = enum_values if key_type == 'cls' else [None]

    # 如果需要计算 key ratio，预先计算所有 key 的覆盖特征总和
    if norm_type == 'kr':
        total_value = sum(calc_fn(key_counts[v]) for v in enum_values) + EPSILON

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts
        curv = float(calc_fn(counts))

        # 根据比例类型选择分母
        if norm_type == 'tr':
            # time ratio: 覆盖特征占总时间段的比例（如 7天/30天）
            sumv = bucket_size
        elif norm_type == 'kr':
            # key ratio: 当前 key 占所有 key 的比例
            sumv = total_value
        else:
            # no ratio: 不计算比例
            sumv = 1.0

        if key_type == 'cls':
            feat_name = f'{count_key}_{count_type}_{norm_type}_{time_type}_{key_value}'
        else:
            feat_name = f'{count_key}_{count_type}_{norm_type}_{time_type}_all'

        feat_map[feat_name] = curv / sumv

    return feat_map


def create_count_stats_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    time_range: list[int] | None = None,
    key_type: Literal['cls', 'all'] = 'cls',
    time_type: Literal['d', 'w', 'h'] = 'd',
):
    """
    计算指定字段在时间序列上的分布统计特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        time_range: 时间范围，如 [0, 30]，表示统计 [0, 30) 时间段内的序列
            None 表示统计整个时间段
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）

    Returns:
        dict: 特征映射表，特征名格式为 {count_key}_stats_{stat}_{time_type}_{si}-{ei}_{v}

    Examples:
        # 计算近30天全局每日搜索次数分布统计
        feat = create_count_stats_feature(user_id, search_values, enum_values, 'query_type', [0, 30], 'all', 'd')

        # 按类别计算近30天每日搜索次数分布统计
        feat = create_count_stats_feature(user_id, search_values, enum_values, 'query_type', [0, 30], 'cls', 'd')
    """
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)
    has_all = True if 'whole' in enum_set else False

    if time_range is None:
        si = 0
        ei = bucket_size
    else:
        si = max(0, time_range[0])
        ei = min(bucket_size, time_range[-1] if len(time_range) == 1 else time_range[1])

    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            if key_value in enum_set:
                key_counts[key_value][bucket] += 1
                total_counts[bucket] += 1
            if has_all:
                key_counts['whole'][bucket] += 1

    feat_map = {'mobile_md5': id_value}
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts
        series = np.array(counts[si:ei], dtype=float)

        if series.size == 0:
            mean_value = 0.0
            std_value = 0.0
            max_value = 0.0
            min_value = 0.0
            median_value = 0.0
            cv_value = 0.0
            active_day_mean_value = 0.0
        else:
            mean_value = float(np.mean(series))
            std_value = float(np.std(series))
            max_value = float(np.max(series))
            min_value = float(np.min(series))
            median_value = float(np.median(series))
            cv_value = std_value / (mean_value + EPSILON)
            active_series = series[series > 0]
            active_day_mean_value = float(np.mean(active_series)) if active_series.size > 0 else 0.0

        suffix = key_value if key_type == 'cls' else 'all'
        feat_map[f'{count_key}_stats_mean_{time_type}_{si}-{ei}_{suffix}'] = mean_value
        feat_map[f'{count_key}_stats_std_{time_type}_{si}-{ei}_{suffix}'] = std_value
        feat_map[f'{count_key}_stats_max_{time_type}_{si}-{ei}_{suffix}'] = max_value
        feat_map[f'{count_key}_stats_min_{time_type}_{si}-{ei}_{suffix}'] = min_value
        feat_map[f'{count_key}_stats_median_{time_type}_{si}-{ei}_{suffix}'] = median_value
        feat_map[f'{count_key}_stats_cv_{time_type}_{si}-{ei}_{suffix}'] = cv_value
        feat_map[f'{count_key}_stats_active_day_mean_{time_type}_{si}-{ei}_{suffix}'] = active_day_mean_value

    return feat_map


def create_burst_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    time_type: Literal['d'] = 'd',
    time_range: list[int] | None = None,
    key_type: Literal['cls', 'all'] = 'cls',
    ratio_window: Literal[1, 3, 7] = 7,
):
    """
    计算指定字段的峰值爆发特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        time_type: 时间维度类型，目前仅支持 'd'，使用 du 字段表示距今几天
        time_range: 时间范围，如 [0, 30]，表示统计 [0, 30) 时间段内的序列
            None 表示统计整个日维时间段
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        ratio_window: burst_ratio 使用的峰值窗口，支持 1、3、7 天

    Returns:
        dict: 特征映射表，包含以下特征：
            - {count_key}_burst_max_1d_count_{time_type}_{si}-{ei}_{v}
            - {count_key}_burst_max_3d_sum_{time_type}_{si}-{ei}_{v}
            - {count_key}_burst_max_7d_sum_{time_type}_{si}-{ei}_{v}
            - {count_key}_burst_ratio_{ratio_window}d_{time_type}_{si}-{ei}_{v}
            - {count_key}_burst_peak_day_index_{time_type}_{si}-{ei}_{v}
    """
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)
    has_all = True if 'whole' in enum_set else False

    if time_range is None:
        si = 0
        ei = bucket_size
    else:
        si = max(0, time_range[0])
        ei = min(bucket_size, time_range[-1] if len(time_range) == 1 else time_range[1])

    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            if key_value in enum_set:
                key_counts[key_value][bucket] += 1
                total_counts[bucket] += 1
            if has_all:
                key_counts['whole'][bucket] += 1

    def max_window_sum(series, window):
        if series.size == 0:
            return 0.0
        cur_window = min(window, series.size)
        return float(max(np.sum(series[idx:idx + cur_window]) for idx in range(series.size - cur_window + 1)))

    feat_map = {'mobile_md5': id_value}
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts
        series = np.array(counts[si:ei], dtype=float)
        suffix = key_value if key_type == 'cls' else 'all'

        if series.size == 0:
            max_1d_count = 0.0
            peak_day_index = float(bucket_size)
        else:
            max_1d_count = float(np.max(series))
            peak_day_index = float(si + int(np.argmax(series))) if max_1d_count > 0 else float(bucket_size)

        max_3d_sum = max_window_sum(series, 3)
        max_7d_sum = max_window_sum(series, 7)
        total_count = float(np.sum(series))
        ratio_value = {1: max_1d_count, 3: max_3d_sum, 7: max_7d_sum}[ratio_window]

        feat_map[f'{count_key}_burst_max_1d_count_{time_type}_{si}-{ei}_{suffix}'] = max_1d_count
        feat_map[f'{count_key}_burst_max_3d_sum_{time_type}_{si}-{ei}_{suffix}'] = max_3d_sum
        feat_map[f'{count_key}_burst_max_7d_sum_{time_type}_{si}-{ei}_{suffix}'] = max_7d_sum
        feat_map[f'{count_key}_burst_ratio_{ratio_window}d_{time_type}_{si}-{ei}_{suffix}'] = ratio_value / (total_count + EPSILON)
        feat_map[f'{count_key}_burst_peak_day_index_{time_type}_{si}-{ei}_{suffix}'] = peak_day_index

    return feat_map


def create_recency_feature(
    id_value,
    count_infos,
    time_range: list[int] | None = None,
):
    """
    计算用户搜索活跃日的时间间隔（Recency）特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含 du 字段（距今天数）
        time_range: 时间范围 [si, ei)，None 表示统计全部 31 天

    Returns:
        dict: 特征映射表，包含以下特征：
            - recency_span: 活跃跨度（first_day - last_day，越大越久远）
            - recency_avg_gap: 活跃日之间平均间隔
            - recency_min_gap: 最小间隔
            - recency_max_gap: 最大间隔
            - recency_std_gap: 间隔标准差
    """
    bucket_size = 31
    si = 0 if time_range is None else max(0, time_range[0])
    ei = bucket_size if time_range is None else min(bucket_size, time_range[1])

    active_days = sorted({item['du'] for item in count_infos if si <= item['du'] < ei})

    feat_map = {'mobile_md5': id_value}

    if len(active_days) == 0:
        feat_map['recency_span'] = 0.0
        feat_map['recency_avg_gap'] = 0.0
        feat_map['recency_min_gap'] = 0.0
        feat_map['recency_max_gap'] = 0.0
        feat_map['recency_std_gap'] = 0.0
        return feat_map

    # du=0 最近，du越大越久远；span = 最大du - 最小du
    feat_map['recency_span'] = float(active_days[-1] - active_days[0])

    if len(active_days) < 2:
        feat_map['recency_avg_gap'] = 0.0
        feat_map['recency_min_gap'] = 0.0
        feat_map['recency_max_gap'] = 0.0
        feat_map['recency_std_gap'] = 0.0
        return feat_map

    gaps = np.diff(active_days).astype(float)
    feat_map['recency_avg_gap'] = float(np.mean(gaps))
    feat_map['recency_min_gap'] = float(np.min(gaps))
    feat_map['recency_max_gap'] = float(np.max(gaps))
    feat_map['recency_std_gap'] = float(np.std(gaps))

    return feat_map


def create_diversity_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    time_type: Literal['d', 'w', 'h'] = 'd',
    time_range: list[int] | None = None,
):
    """
    计算指定字段的多样性特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        time_range: 时间范围，如 [0, 7, 30]，表示统计指定时间段内的数据
            None 表示统计整个时间段

    Returns:
        dict: 特征映射表，包含以下特征：
            - {count_key}_div_count_{time_type}: key 的数目
            - {count_key}_div_entropy_{time_type}: key 的熵
            - {count_key}_div_dominant_{time_type}: 最主要的 key
            - {count_key}_div_dominant_ratio_{time_type}: 最主要 key 占比

    Examples:
        # 计算整个30天内的多样性
        feat = create_diversity_feature(user_id, search_values, enum_values, 'query_type', 'd')

        # 计算最近7天的多样性
        feat = create_diversity_feature(user_id, search_values, enum_values, 'query_type', 'd', [0, 7])
    """
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)

    # 默认统计整个时间段
    if time_range is None:
        si = 0
        ei = bucket_size
    else:
        si = time_range[0]
        ei = time_range[-1] if len(time_range) == 1 else time_range[1]

    # 统计各枚举值的频次
    key_counter = Counter()

    for item in count_infos:
        # 统一字段值格式：去除连字符和首尾空格
        key_value = item[count_key].replace('-', '').strip()
        if key_value in enum_set:
            bucket = get_bucket(item)
            if si <= bucket < ei:
                key_counter[key_value] += 1

    total_count = sum(key_counter.values())

    feat_map = {'mobile_md5': id_value}

    # 1. key 的数目
    count = len(key_counter)
    feat_map[f'{count_key}_div_count_{time_type}'] = float(count)

    # 2. key 的熵
    if total_count > 0:
        probs = [c / total_count for c in key_counter.values()]
        entropy = -sum(p * np.log(p + EPSILON) for p in probs)
    else:
        entropy = 0.0
    feat_map[f'{count_key}_div_entropy_{time_type}'] = float(entropy)

    # 3. 最主要的 key（按 enum_values 顺序转化为类别 id + 1，0 表示无数据）
    if total_count == 0:
        dominant_id = 0
    else:
        dominant_key = key_counter.most_common(1)[0][0]
        dominant_id = enum_values.index(dominant_key) + 1
    feat_map[f'{count_key}_div_dominant_{time_type}'] = dominant_id

    # 4. 最主要 key 占比
    if key_counter and total_count > 0:
        dominant_key = key_counter.most_common(1)[0][0]
        dominant_ratio = key_counter[dominant_key] / total_count
    else:
        dominant_ratio = 0.0
    feat_map[f'{count_key}_div_dominant_ratio_{time_type}'] = float(dominant_ratio)

    return feat_map


def create_trend_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    time_type: Literal['d', 'w', 'h'] = 'd',
    key_type: Literal['cls', 'all'] = 'cls',
    n: int = 7,
    window: int = 30,
):
    """
    计算指定字段的趋势特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算增长率
            - 'all': 只计算总量增长率
        n: 最近的时间段长度（如最近7天）
        window: 总时间窗口长度（如30天）

    Returns:
        dict: 特征映射表，包含以下特征：
            - {count_key}_trend_{time_type}_{v}: 搜索次数增长率（各类别或全局）
            - {count_key}_trend_div_{time_type}: 类别数相对增长率

    Examples:
        # 计算最近7天相对于前23天的增长率
        feat = create_trend_feature(user_id, search_values, enum_values, 'query_type', 'd', 'cls', 7, 30)

        # 只计算全局增长率
        feat = create_trend_feature(user_id, search_values, enum_values, 'query_type', 'd', 'all', 7, 30)
    """
    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type)
    has_all = True if 'whole' in enum_set else False

    # 按时间桶统计各枚举值的频次
    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            if key_value in enum_set:
                key_counts[key_value][bucket] += 1
                total_counts[bucket] += 1
            if has_all:
                key_counts['whole'][bucket] += 1

    # 时间段划分：
    # counts[i] 表示距今 i 天的数据
    # - 最近 n 天：counts[0:n]（从今天到 n-1 天前）
    # - 历史 (window - n) 天：counts[n:window]（从 n 天前到 window-1 天前）
    recent_range = (0, min(n, bucket_size))
    history_range = (n, min(window, bucket_size))

    feat_map = {'mobile_md5': id_value}

    # 处理各枚举值或全局总量
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts

        # 计算增长率
        recent_count = sum(counts[recent_range[0]:recent_range[1]])
        history_count = sum(counts[history_range[0]:history_range[1]])

        # 计算实际天数
        recent_days = recent_range[1] - recent_range[0]
        history_days = history_range[1] - history_range[0]

        # 增长率 = (recent_avg) / (history_avg) - 1
        recent_avg = recent_count / recent_days if recent_days > 0 else 0
        history_avg = history_count / history_days if history_days > 0 else 0

        if history_avg > EPSILON:
            growth_rate = recent_avg / history_avg - 1.0
        else:
            # 如果历史平均为0，且近期有数据，设为极大值
            growth_rate = 100.0 if recent_count > 0 else 0.0

        if key_type == 'cls':
            feat_name = f'{count_key}_trend_{time_type}-{n}_{key_value}'
        else:
            feat_name = f'{count_key}_trend_{time_type}-{n}_all'

        feat_map[feat_name] = float(growth_rate)

    # 计算类别数相对增长率
    recent_div = sum(1 for v in enum_values if sum(key_counts[v][recent_range[0]:recent_range[1]]) > 0)
    history_div = sum(1 for v in enum_values if sum(key_counts[v][history_range[0]:history_range[1]]) > 0)

    if history_div > 0:
        div_growth_rate = recent_div / history_div - 1.0
    else:
        div_growth_rate = 0.0 if recent_div == 0 else 100.0

    feat_map[f'{count_key}_trend_div_{time_type}-{n}'] = float(div_growth_rate)

    return feat_map


def test_process_search():
    """测试搜索特征处理"""
    # 加载枚举数据
    enum_file = "test_data/enum_data.json"
    enum_data = load_json(enum_file)
    enum_map = {item['key']: item for item in enum_data}

    # 加载数据
    df = pl.scan_parquet('test_data/union_sample.parquet')
    default_t = datetime.strptime(str('20260424'), '%Y%m%d').timestamp()
    df = merge_user_date(df, 'mobile_md5', None, default_t)
    df = df.select(['mobile_md5', 'search', 'date'])
    df = preprocess_raw_search(df, valid_window=30)
    #df = pl.scan_parquet('search_sample.parquet')

    # 按星期独立统计
    cur_enum = enum_map['兴趣检索']
    sep_range = [0, 1, 2, 3, 4, 5, 6, 7]

    feats = []
    for row in df.collect(engine="streaming").iter_rows(named=True):
        search_values = row['search'] if row['search'] else []
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, cur_enum['value'], 'query_type', sep_range, 'cls', 'w', 'sep', 'tr')
        #feat = create_count_cover_feature(
        #    row['mobile_md5'], search_values, cur_enum['value'], 'query_type', 'd', 'last')
        feats.append(feat)

    result_df = pl.DataFrame(feats)
    result_df.write_parquet('output/search.parquet')


if __name__ == '__main__':
    test_process_search()
