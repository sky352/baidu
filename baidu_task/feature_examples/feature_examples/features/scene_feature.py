"""
搜索特征处理器

主要功能：
- create_newcls_count_time_feature: 计算指定字段按时间维度统计特征（支持独立/累计、比例计算）
- create_newcls_count_cover_feature: 计算指定字段在不同时间桶中的覆盖特征（支持覆盖数/最长连续/最近触发）
- create_newcls_diversity_feature: 计算指定字段的多样性特征（数目、熵、最主要key及其占比）
- create_newcls_trend_feature: 计算指定字段的趋势特征（搜索次数增长率、类别数相对增长率）
"""
from __future__ import annotations

from datetime import datetime
from collections import Counter
from typing import Literal
import pickle
import json

import numpy as np
import polars as pl

from loguru import logger


# ========== 全局变量和路径 ==========
_query_classify_map = None
_query_classify_path = None


def set_query_classify_path(query_path):
    """设置查询分类映射文件路径"""
    global _query_classify_path
    if query_path is not None:
        _query_classify_path = query_path


def _get_query_classify_map():
    """获取查询分类映射，延迟加载单例"""
    global _query_classify_map, _query_classify_path
    if _query_classify_map is None:
        if _query_classify_path is None:
            raise ValueError("_query_classify_path 未设置，请先调用 set_query_classify_path()")
        #_query_classify_map = load_json(_query_classify_path)
        _query_classify_map = load_pickle(_query_classify_path)
    return _query_classify_map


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


def load_pickle(filename):
    """
    Read pickle file
    """
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        logger.error('Read PickleFile={} failed, err_msg={}'.format(filename, e))
        raise e


def _get_bucket_config(time_type: Literal['d', 'w', 'h'], valid_window=31):
    """
    获取时间桶配置：桶大小和索引函数

    Args:
        time_type: 时间类型 ('d'=天, 'w'=星期, 'h'=小时)
        valid_window: 有效时间窗口大小（天数），影响 time_type='d' 时的桶数量

    Returns:
        tuple: (bucket_size, get_bucket_func)
    """
    if time_type == 'd':
        return valid_window, lambda item: item['du']
    elif time_type == 'w':
        return 7, lambda item: datetime.fromtimestamp(item["ts"]).weekday()
    elif time_type == 'h':
        return 24, lambda item: datetime.fromtimestamp(item["ts"]).hour
    else:
        raise ValueError(f"Invalid time_type: {time_type}")


def _validate_time_range(time_range):
    """
    验证 time_range 参数有效性

    Args:
        time_range: 时间范围列表

    Raises:
        ValueError: 当 time_range 长度小于2时

    Returns:
        验证通过后原样返回 time_range
    """
    if time_range is not None and len(time_range) < 2:
        raise ValueError(f"time_range must have at least 2 elements, got {time_range}")
    return time_range


def create_newcls_count_time_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    key_map=None,
    time_range=None,
    valid_window=31,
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
        key_map: 键值映射字典，将原始值映射到新的分类（未匹配的映射为 '_not_exist_'）
                如果为 None，则使用全局 query_classify_map（避免跨进程序列化）
        time_range: 时间范围列表，如 [0, 3, 7, 14, 31]
        valid_window: 有效时间窗口大小（天数），默认为31天，影响 time_type='d' 时的桶数量
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        time_type: 时间维度类型
            - 'd': 按天统计，valid_window 天（使用 du 字段）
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
        feat = create_newcls_count_time_feature(
            user_id, search_values, enum_values, 'query', key_map, sep_range, 31, 'cls', 'd', 'sep', 'kr')

        # 按星期累计统计，总量模式
        acc_range = [0, 1, 2, 3, 4, 5, 6, 7]
        feat = create_newcls_count_time_feature(
            user_id, search_values, enum_values, 'query', key_map, acc_range, 31, 'all', 'w', 'acc', 'nr')
    """
    # 优先使用全局变量（避免跨进程序列化）
    if key_map is None:
        key_map = _get_query_classify_map()

    EPSILON = 1e-6

    # === 构建统计表（内联逻辑） ===
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type, valid_window)

    # 预过滤 key_map，只保留映射结果在 enum_set 中的键值对
    if enum_values:
        filtered_key_map = {k: v for k, v in key_map.items() if any(x in enum_set for x in v)}
    else:
        filtered_key_map = {}

    # 初始化计数表
    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    # 遍历记录进行统计
    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        mapped_values = filtered_key_map.get(key_value, ['_not_exist_'])
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            for v in mapped_values:
                if v in enum_set:
                    key_counts[v][bucket] += 1
                    total_counts[bucket] += 1
    # === 统计表构建完成 ===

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


def create_newcls_count_cover_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    key_map=None,
    valid_window=31,
    key_type: Literal['cls', 'all'] = 'cls',
    time_type: Literal['d', 'w', 'h'] = 'd',
    count_type: Literal['intv', 'maxc', 'last'] = 'intv',
):
    """
    计算指定字段在不同时间桶中的覆盖特征

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query_type'）
        key_map: 键值映射字典，将原始值映射到新的分类（未匹配的映射为 '_not_exist_'）
                如果为 None，则使用全局 query_classify_map（避免跨进程序列化）
        valid_window: 有效时间窗口大小（天数），默认为31天，影响 time_type='d' 时的桶数量
        key_type: 统计维度类型
            - 'cls': 按各枚举值分别计算
            - 'all': 只计算总量（所有枚举值的总和）
        time_type: 时间维度类型
            - 'd': 按天统计，valid_window 天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        count_type: 统计模式
            - 'intv': 覆盖数，统计非零桶的数量
            - 'maxc': 最长连续，统计连续非零桶的最大长度
            - 'last': 最近触发，统计最后一个非零桶的索引（无触发返回 bucket_size）

    Returns:
        dict: 特征映射表，特征名格式为 {count_key}_{count_type}_{time_type}_{v}

    Examples:
        # 计算按天的覆盖天数（各类别）
        feat = create_newcls_count_cover_feature(
            user_id, search_values, enum_values, 'query', key_map, 'cls', 'd', 'intv')

        # 计算按天的覆盖数（全量）
        feat = create_newcls_count_cover_feature(
            user_id, search_values, enum_values, 'query', key_map, 'all', 'd', 'intv')

        # 计算按天的最长连续天数
        feat = create_newcls_count_cover_feature(
            user_id, search_values, enum_values, 'query', key_map, 'cls', 'd', 'maxc')

        # 计算按天的最近触发天数索引（未触发返回 31）
        feat = create_newcls_count_cover_feature(
            user_id, search_values, enum_values, 'query', key_map, 'cls', 'd', 'last')
    """
    # 优先使用全局变量（避免跨进程序列化）
    if key_map is None:
        key_map = _get_query_classify_map()

    # === 构建统计表（内联逻辑） ===
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type, valid_window)

    # 预过滤 key_map，只保留映射结果在 enum_set 中的键值对
    if enum_values:
        filtered_key_map = {k: v for k, v in key_map.items() if any(x in enum_set for x in v)}
    else:
        filtered_key_map = {}

    # 初始化计数表
    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    # 遍历记录进行统计
    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        mapped_values = filtered_key_map.get(key_value, ['_not_exist_'])
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            for v in mapped_values:
                if v in enum_set:
                    key_counts[v][bucket] += 1
                    total_counts[bucket] += 1
    # === 统计表构建完成 ===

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
        # last: 统计最后一个非零桶的索引
        def calc_fn(counts):
            mask = np.array(counts, dtype=bool)
            return np.flatnonzero(mask)[0] if mask.any() else bucket_size
    else:
        raise ValueError(f"Invalid count_type: {count_type}")

    feat_map = {'mobile_md5': id_value}

    # 'all' 类型只需遍历一次，'cls' 类型需遍历所有枚举值
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts

        if key_type == 'cls':
            feat_name = f'{count_key}_{count_type}_{time_type}_{key_value}'
        else:
            feat_name = f'{count_key}_{count_type}_{time_type}_all'

        feat_map[feat_name] = float(calc_fn(counts))

    return feat_map


def create_newcls_diversity_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    key_map=None,
    valid_window=31,
    time_type: Literal['d', 'w', 'h'] = 'd',
    time_range: list[int] | None = None,
):
    """
    计算指定字段的多样性特征（支持 key_map 映射）

    Args:
        id_value: 用户ID（如 mobile_md5）
        count_infos: 记录列表，每个记录包含时间信息和统计字段
        enum_values: 枚举值列表（如 query_type 列表）
        count_key: 记录中用于统计的字段名（如 'query'）
        key_map: 键值映射字典，将原始值映射到新的分类（未匹配的映射为 '_not_exist_'）
                如果为 None，则使用全局 query_classify_map（避免跨进程序列化）
        valid_window: 有效时间窗口大小（天数），默认为31天，影响 time_type='d' 时的桶数量
        time_type: 时间维度类型
            - 'd': 按天统计，valid_window 天（使用 du 字段）
            - 'w': 按星期统计，0-6（使用 weekday）
            - 'h': 按小时统计，0-23（使用 hour）
        time_range: 时间范围，如 [0, 7, 30]，表示统计指定时间段内的数据
            None 表示统计整个时间段
            必须至少包含2个元素 [start, end]

    Returns:
        dict: 特征映射表，包含以下特征：
            - {count_key}_div_count_{time_type}: key 的数目
            - {count_key}_div_entropy_{time_type}: key 的熵
            - {count_key}_div_dominant_{time_type}: 最主要的 key
            - {count_key}_div_dominant_ratio_{time_type}: 最主要 key 占比

    Examples:
        # 计算整个30天内的多样性
        feat = create_newcls_diversity_feature(
            user_id, search_values, enum_values, 'query', key_map, 'd')

        # 计算最近7天的多样性
        feat = create_newcls_diversity_feature(
            user_id, search_values, enum_values, 'query', key_map, 'd', [0, 7])
    """
    # 优先使用全局变量（避免跨进程序列化）
    if key_map is None:
        key_map = _get_query_classify_map()

    EPSILON = 1e-6
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type, valid_window)

    # 预过滤 key_map，只保留映射结果在 enum_set 中的键值对
    if enum_values:
        filtered_key_map = {k: v for k, v in key_map.items() if any(x in enum_set for x in v)}
    else:
        filtered_key_map = {}

    # 设置时间范围过滤
    if time_range is None:
        si, ei = 0, bucket_size
    else:
        time_range = _validate_time_range(time_range)
        si, ei = time_range[0], time_range[1]

    # 统计各枚举值的频次（经过 key_map 映射后）
    key_counter = Counter()

    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        mapped_values = filtered_key_map.get(key_value, ['_not_exist_'])
        bucket = get_bucket(item)
        if si <= bucket < ei:
            for v in mapped_values:
                if v in enum_set:
                    key_counter[v] += 1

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


def create_newcls_trend_feature(
    id_value,
    count_infos,
    enum_values,
    count_key,
    key_map=None,
    valid_window=31,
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
        count_key: 记录中用于统计的字段名（如 'query'）
        key_map: 键值映射字典，将原始值映射到新的分类（未匹配的映射为 '_not_exist_'）
                如果为 None，则使用全局 query_classify_map（避免跨进程序列化）
        valid_window: 有效时间窗口大小（天数），默认为31天，影响 time_type='d' 时的桶数量
        time_type: 时间维度类型
            - 'd': 按天统计，31天（使用 du 字段，counts[i] 代表距今 i 天）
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

    Note:
        counts[i] 代表距今 i 天：
        - counts[0] = 今天（最新）
        - counts[1] = 昨天
        - ...
        近 n 天 = counts[0:n]
        历史 (window-n) 天 = counts[n:window]
        增长率 = (近 n 天平均) / (历史 (window-n) 天平均) - 1

    Examples:
        # 计算最近7天相对于前23天的增长率
        feat = create_newcls_trend_feature(
            user_id, search_values, enum_values, 'query', key_map, 'd', 'cls', 7, 30)

        # 只计算全局增长率
        feat = create_newcls_trend_feature(
            user_id, search_values, enum_values, 'query', key_map, 'd', 'all', 7, 30)
    """
    # 优先使用全局变量（避免跨进程序列化）
    if key_map is None:
        key_map = _get_query_classify_map()

    EPSILON = 1e-6

    # === 构建统计表（内联逻辑） ===
    enum_set = set(enum_values)
    bucket_size, get_bucket = _get_bucket_config(time_type, valid_window)

    # 预过滤 key_map，只保留映射结果在 enum_set 中的键值对
    if enum_values:
        filtered_key_map = {k: v for k, v in key_map.items() if any(x in enum_set for x in v)}
    else:
        filtered_key_map = {}

    # 初始化计数表
    key_counts = {v: [0] * bucket_size for v in enum_values}
    total_counts = [0] * bucket_size

    # 遍历记录进行统计
    for item in count_infos:
        key_value = item[count_key].replace('-', '').strip()
        mapped_values = filtered_key_map.get(key_value, ['_not_exist_'])
        bucket = get_bucket(item)
        if 0 <= bucket < bucket_size:
            for v in mapped_values:
                if v in enum_set:
                    key_counts[v][bucket] += 1
                    total_counts[bucket] += 1
    # === 统计表构建完成 ===

    # 确保参数在有效范围内
    n = min(n, window)
    n = max(n, 1)  # 至少1天

    feat_map = {'mobile_md5': id_value}

    # 处理各枚举值或全局总量
    values_to_process = enum_values if key_type == 'cls' else [None]

    for key_value in values_to_process:
        counts = key_counts[key_value] if key_type == 'cls' else total_counts

        # 计算增长率：近 n 天平均 / 历史 (window-n) 天平均 - 1
        # counts[i] 代表距今 i 天，counts[0:n] = 近 n 天
        recent_count = sum(counts[0:n])
        history_count = sum(counts[n:window])

        recent_avg = recent_count / n
        history_len = window - n
        history_avg = history_count / history_len if history_len > 0 else 0

        if history_avg > EPSILON:
            growth_rate = recent_avg / history_avg - 1.0
        else:
            # 如果历史平均为0，且近期有数据，设为极大值
            growth_rate = 100.0 if recent_count > 0 else 0.0

        if key_type == 'cls':
            feat_name = f'{count_key}_trend_{time_type}_{key_value}'
        else:
            feat_name = f'{count_key}_trend_{time_type}_all'

        feat_map[feat_name] = float(growth_rate)

    # 计算类别数相对增长率：近 n 天有数据的类别数 vs 历史 (window-n) 天
    recent_div = sum(1 for v in enum_values if sum(key_counts[v][0:n]) > 0)
    history_div = sum(1 for v in enum_values if sum(key_counts[v][n:window]) > 0)

    if history_div > 0:
        div_growth_rate = recent_div / history_div - 1.0
    else:
        div_growth_rate = 0.0 if recent_div == 0 else 100.0

    feat_map[f'{count_key}_trend_div_{time_type}'] = float(div_growth_rate)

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

    query_classify_file = "test_data/query_classify_map.json"
    query_classify_map = load_json(query_classify_file)
    logger.info(query_classify_map.get('怎么了解股票', ['_not_exist_']))

    # 按星期独立统计
    cur_enum = enum_map['兴趣检索/投顾语义']
    sep_range = [0, 1, 2, 3, 4, 5, 6, 7]

    feats = []
    for row in df.collect(engine="streaming").iter_rows(named=True):
        search_values = row['search'] if row['search'] else []
        feat = create_newcls_count_time_feature(
            row['mobile_md5'], search_values, cur_enum['value'], 'query', query_classify_map, sep_range, 'cls', 'w', 'acc', 'nr')

        feats.append(feat)

    result_df = pl.DataFrame(feats)
    result_df.write_parquet('output/scene.parquet')


if __name__ == '__main__':
    test_process_search()
