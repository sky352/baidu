"""
特征处理器 - 统一特征计算接口

主要功能：
- 提供统一的接口调用各类特征计算函数
- 支持配置化的特征计算流程
- 集成 meg_feature, search_feature, scene_feature 的特征计算能力
"""

import os
import json
import pickle
import sys
import gc
import glob
from typing import Literal
import time
from datetime import datetime

import multiprocessing as mp
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor

import math
import polars as pl
from loguru import logger

from .meg_feature import (
    create_cate_feature,
    create_multihot_feature,
    create_multifloat_feature,
)
from .search_feature import (
    create_count_time_feature,
    create_count_cover_feature,
    create_diversity_feature,
    create_trend_feature,
    create_burst_feature,
    create_recency_feature,
)
from .scene_feature import (
    create_newcls_count_time_feature,
    create_newcls_count_cover_feature,
    create_newcls_trend_feature,
    create_newcls_diversity_feature,
    set_query_classify_path as scene_set_query_classify_path,
)

logger.add(
    os.path.join("./log", "process_feature.log"),
    rotation="100 MB",
    level="INFO"
)


# ========== 全局变量和路径 ==========
_app_classify_map = None
_app_classify_path = None

_query_classify_map = None
_query_classify_path = None

_bjh_classify_map = None
_bjh_classify_path = None


def load_json(filename):
    """从JSON文件加载数据。

    Args:
        filename: JSON文件路径

    Returns:
        加载的数据字典，失败时返回 None

    Raises:
        无异常，失败时记录日志并返回 None
    """
    try:
        with open(filename, 'rb') as f:
            data = json.loads(f.read())
        return data
    except Exception as e:
        logger.error('Read JsonFile={} failed, err_msg={}'.format(filename, e))
        return None


def save_json(filename, data):
    """
    Save json file
    """
    try:
        with open(filename, 'w', encoding='utf8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        logger.error('Save JsonFile={} failed, err_msg={}'.format(filename, e))
        raise e


def load_pickle(filename):
    """从pickle文件加载数据。

    Args:
        filename: pickle文件路径

    Returns:
        反序列化后的对象

    Raises:
        Exception: 读取失败时抛出异常
    """
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        logger.error('Read PickleFile={} failed, err_msg={}'.format(filename, e))
        raise e


def dedupe_drop_null_rows(df: pl.DataFrame, id_col: str, cols: list[str]) -> pl.DataFrame:
    return (
        df
        .filter(pl.any_horizontal(pl.col(c).is_not_null() for c in cols))
        .unique(subset=[id_col], keep="first")
    )


def init_global_file(file_path_map):
    """初始化全局分类映射文件。

    加载应用分类、查询分类和百家号分类的映射数据到全局变量。

    Args:
        file_path_map: 包含各类分类文件路径的字典
            - app_classify_path: 应用分类JSON文件路径
            - query_classify_path: 查询分类JSON文件路径
            - bjh_classify_path: 百家号分类JSON文件路径

    Note:
        此函数会修改全局变量 _app_classify_map, _query_classify_map, _bjh_classify_map
    """
    #_query_classify_map = load_pickle(file_path_map['query_classify_path'])
    global _app_classify_map, _query_classify_map, _bjh_classify_map
    _app_classify_map = load_json(file_path_map['app_classify_path'])
    #_query_classify_map = load_json(file_path_map['query_classify_path'])
    _query_classify_map = load_pickle(file_path_map['query_classify_path'])
    _bjh_classify_map = load_json(file_path_map['bjh_classify_path'])


# ========== 延迟加载获取函数 ==========
def _get_app_classify_map():
    """获取应用分类映射，延迟加载单例"""
    global _app_classify_map, _app_classify_path
    if _app_classify_map is None:
        if _app_classify_path is None:
            raise ValueError("_app_classify_path 未设置，请先调用 set_classify_paths()")
        _app_classify_map = load_json(_app_classify_path)
    return _app_classify_map


def _get_query_classify_map():
    """获取查询分类映射，延迟加载单例"""
    global _query_classify_map, _query_classify_path
    if _query_classify_map is None:
        if _query_classify_path is None:
            raise ValueError("_query_classify_path 未设置，请先调用 set_classify_paths()")
        #_query_classify_map = load_json(_query_classify_path)
        _query_classify_map = load_pickle(_query_classify_path)
    return _query_classify_map


def _get_bjh_classify_map():
    """获取百家号分类映射，延迟加载单例"""
    global _bjh_classify_map, _bjh_classify_path
    if _bjh_classify_map is None:
        if _bjh_classify_path is None:
            raise ValueError("_bjh_classify_path 未设置，请先调用 set_classify_paths()")
        _bjh_classify_map = load_json(_bjh_classify_path)
    return _bjh_classify_map


# ========== 批量设置路径函数 ==========
def set_classify_paths(app_path=None, query_path=None, bjh_path=None):
    """批量设置分类映射文件路径

    Args:
        app_path: 应用分类路径
        query_path: 查询分类路径
        bjh_path: 百家号分类路径
    """
    global _app_classify_path, _query_classify_path, _bjh_classify_path
    if app_path is not None:
        _app_classify_path = app_path
    if query_path is not None:
        _query_classify_path = query_path
    if bjh_path is not None:
        _bjh_classify_path = bjh_path
    logger.info(_query_classify_path)


# ========== 子进程初始化器 ==========
def init_worker(app_path=None, query_path=None, bjh_path=None):
    """子进程初始化器，设置分类映射路径"""
    set_classify_paths(app_path, query_path, bjh_path)
    # 同时初始化 scene_feature 模块的全局变量
    if query_path is not None:
        scene_set_query_classify_path(query_path)


def get_user_date(date, default_date):
    """将日期字符串转换为时间戳。

    Args:
        date: 日期字符串，格式如 "2026-01-01" 或 "2026-01-01 12:00:00"
        default_date: 默认日期字符串，格式如 "20260101"，当date无效时使用

    Returns:
        float: Unix时间戳（秒），失败时返回空字符串

    Raises:
        Exception: default_date格式无效时抛出异常

    Note:
        - 优先使用date参数转换为时间戳
        - date无效时使用default_date参数
        - 两者都无效时使用当前时间
    """
    cur_t = ""
    if date:
        t = date.split(' ')[0].replace('-', '')
        try:
            cur_t = datetime.strptime(t, '%Y%m%d').timestamp()
        except Exception as e:
            logger.error('d={}, e={}'.format(t, e))
            sys.exit(1)
            cur_t = ""

    if not cur_t:
        try:
            if default_date:
                cur_t = datetime.strptime(str(default_date), '%Y%m%d')
                cur_t = cur_t.timestamp()
            else:
                cur_t = time.time()
        except Exception as e:
            cur_t = ""
            raise e
    return cur_t


def preprocess_meg_feature(task_id, idx, df_path, enum_data, mid_save_dir, save_dir):
    """处理MEG（移动端画像）特征。

    对MEG数据进行预处理，并生成类别特征、多值特征和多浮点特征。

    Args:
        task_id: 任务标识ID
        idx: 数据块索引编号
        df: MEG数据LazyFrame，包含用户画像信息
        enum_data: 枚举映射数据，key为特征名，value为枚举值列表
        mid_save_dir: 中间结果保存目录
        save_dir: 特征结果保存目录

    Raises:
        无异常，失败时记录日志

    Note:
        处理的特征类型包括：
        - 类别特征：性别、年龄、星座等（使用create_cate_feature）
        - 多值特征：特色人群、应用列表等（使用create_multihot_feature）
        - 多浮点特征：设备品牌、运营商等（使用create_multifloat_feature）
    """

    feat_save_path = df_path.replace(mid_save_dir, save_dir)

    df = pl.scan_parquet(df_path)
    uids = df.select(['mobile_md5']).collect()['mobile_md5'].to_list()

    feats = [df.select(['mobile_md5'])]
    # 处理类别特征
    valid_cols = set(df.collect_schema().names())
    for idx, enum in enumerate(enum_data):
        if enum['data_source'] != 'meg':
            continue
        col = enum['key']
        if col not in valid_cols:
            #logger.error(f'Unknown col: {col}')
            #raise Exception(f'Unknown col: {col}')
            continue
        
        thresh = enum.get('thresh', 0)
        if enum['type'] == 'categorial':
            cls2id = dict()
            for edx, v in enumerate(enum['value']):
                cid = edx + 1
                if isinstance(v, list):
                    for sv in v:
                        cls2id[sv] = cid
                else:
                    cls2id[v] = cid
            cur_df = create_cate_feature(
                df, cls2id, 'mobile_md5', col, col + '_weight', thresh=thresh)
        elif enum['type'] == 'multi_categorial':
            cur_df = create_multihot_feature(
                df, enum['value'], 'mobile_md5', col, col + '_weight', thresh=thresh)
        elif enum['type'] == 'multi_float':
            cur_df = create_multifloat_feature(df, enum['value'], 'mobile_md5', col, col + '_weight')
            if 'device' in col:
                cols = [c for c in cur_df.collect_schema().names() if c != 'mobile_md5']  # 筛选需要归一化的列
                row_max = pl.max_horizontal([pl.col(c) for c in cols])
                cur_df = cur_df.with_columns(
                    [(pl.col(c) / (row_max + 1e-9)).alias(c) for c in cols]
                )
            elif 'applist' in col:
                d_df = df.select(['date']).with_columns([
                    pl.col('date') - thresh * 86400
                ])
                cur_df = pl.concat(
                    [cur_df, d_df],
                    how="horizontal",
                )
                cur_df = cur_df.with_columns([
                    (pl.col(col) - pl.col("date")).alias(col)
                    for col in cur_df.collect_schema().names()
                ]).drop("date")
        elif enum['type'] == 'numeric':
            cur_df = df.select(['mobile_md5', col]).with_columns([
                pl.col(col).cast(pl.Float32)
            ])
        else:
            raise Exception(f'Unknown type: {enum["type"]}')

        cur_df = cur_df.drop('mobile_md5')
        feats.append(cur_df)

    feat_df = pl.concat(
        feats,
        how="horizontal",
    )

    feat_df.collect(streaming=True).write_parquet(feat_save_path)

    return uids


def preprocess_search_feature(task_id, idx, df_path, enum_map, mid_save_dir, save_dir):
    """处理搜索特征。

    对搜索行为数据进行预处理，生成各类统计特征。

    Args:
        task_id: 任务标识ID
        idx: 数据块索引编号
        df: 搜索数据LazyFrame，包含用户搜索记录
        enum_map: 枚举映射字典
        mid_save_dir: 中间结果保存目录
        save_dir: 特征结果保存目录

    Raises:
        无异常，失败时记录日志

    Note:
        生成的特征类型包括：
        - 计数时间特征（create_count_time_feature）：按天、周、小时维度的累计/分段统计
        - 覆盖统计特征（create_count_cover_feature）：覆盖计数、区间分布、最近触发时间
        - 多样性特征（create_diversity_feature）：类别多样性指标
        - 趋势特征（create_trend_feature）：类别变化趋势分析
    """
    logger.info(f'processing {idx}')

    feat_save_path = df_path.replace(mid_save_dir, save_dir)

    df = pl.scan_parquet(df_path)

    feats = []
    cur_enum = enum_map['兴趣检索']
    for row in df.collect(streaming=True).iter_rows(named=True):
        #if row['mobile_md5'] == '0002ca8b2b62113eac9379d9b086ca9d':
        #    logger.info(row)
        #    logger.info(mid_save_path)
        #    sys.exit(1)
        #else:
        #    continue
        search_values = row['search'] if row['search'] else []
        feat_map = dict()
        enum_values = enum_map['兴趣检索']['value']
        ### 总体检索统计
        # 天
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 3, 7, 14, 31], 'cls', 'd', 'acc', 'nr')
        feat_map.update(feat)
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 3, 7, 14, 31], 'cls', 'd', 'acc', 'tr')
        feat_map.update(feat)
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 3, 7, 14, 31], 'cls', 'd', 'acc', 'kr')
        feat_map.update(feat)
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 7, 14, 21, 31], 'cls', 'd', 'sep', 'tr')
        feat_map.update(feat)
        # 周中、周末
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 5, 7], 'cls', 'w', 'sep', 'tr')
        feat_map.update(feat)
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', [0, 5, 7], 'cls', 'w', 'sep', 'kr')
        feat_map.update(feat)
        # 小时
        feat = create_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type',
            [0, 8, 12, 14, 19, 24], 'cls', 'h', 'sep', 'tr')
        feat_map.update(feat)
        ### End: 总体检索统计

        ### 总体覆盖统计
        # 覆盖计数
        feat = create_count_cover_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', 'cls', 'd', 'intv', 'tr')
        feat_map.update(feat)
        feat = create_count_cover_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', 'cls', 'w', 'intv', 'tr')
        feat_map.update(feat)
        feat = create_count_cover_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', 'cls', 'h', 'intv', 'tr')
        feat_map.update(feat)
        # 最近触发
        feat = create_count_cover_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', 'cls', 'd', 'last', 'nr')
        feat_map.update(feat)
        feat = create_count_cover_feature(
            row['mobile_md5'], search_values, enum_values, 'query_type', 'cls', 'd', 'maxc', 'nr')
        feat_map.update(feat)
        ### End: 总体覆盖统计

        # 类别多样性特征
        feat = create_diversity_feature(
            row['mobile_md5'], search_values, enum_map['兴趣检索']['value'], 'query_type', 'd')
        feat_map.update(feat)

        # 峰值爆发特征
        feat = create_burst_feature(
            row['mobile_md5'], search_values, enum_map['兴趣检索']['value'],
            'query_type', 'd', [0, 30], 'cls', 7)
        feat_map.update(feat)

        # 类别趋势特征
        feat = create_trend_feature(
            row['mobile_md5'], search_values, enum_map['兴趣检索']['value'],
            'query_type', 'd', 'cls', 4, 30)
        feat_map.update(feat)
        feat = create_trend_feature(
            row['mobile_md5'], search_values, enum_map['兴趣检索']['value'],
            'query_type', 'd', 'cls', 7, 30)
        feat_map.update(feat)
        feat = create_trend_feature(
            row['mobile_md5'], search_values, enum_map['兴趣检索']['value'],
            'query_type', 'd', 'cls', 14, 30)
        feat_map.update(feat)

        # 时间间隔/Recency 特征
        feat = create_recency_feature(row['mobile_md5'], search_values)
        feat_map.update(feat)

        feats.append(feat_map)

    feat_df = pl.DataFrame(feats)
    feat_df.write_parquet(feat_save_path)
    return feat_save_path


def preprocess_bjh_feature(task_id, idx, df_path, enum_map, mid_save_dir, save_dir):
    """处理百家号特征。

    对百家号阅读行为数据进行预处理，生成作者类型相关的特征。

    Args:
        task_id: 任务标识ID
        idx: 数据块索引编号
        df: 百家号数据LazyFrame，包含用户百家号阅读记录
        enum_map: 枚举映射字典
        mid_save_dir: 中间结果保存目录
        save_dir: 特征结果保存目录

    Raises:
        无异常，失败时记录日志

    Note:
        生成的特征类型包括：
        - 类别计数时间特征（create_newcls_count_time_feature）
        - 目前主要处理3年时间范围内的特征统计
        - 可扩展添加覆盖特征和趋势特征
    """
    bjh_classify_map = _get_bjh_classify_map()  # 延迟加载单例
    feat_save_path = df_path.replace(mid_save_dir, save_dir)

    df = pl.scan_parquet(df_path)

    feats = []
    for row in df.collect(streaming=True).iter_rows(named=True):
        search_values = row['baijiahao'] if row['baijiahao'] else []
        feat_map = dict()
        enum_values = enum_map['author_types']['value']

        sep_range = [0, 365 * 3]
        feat = create_newcls_count_time_feature(
            row['mobile_md5'], search_values, enum_values, 'author_c_id',
            bjh_classify_map, sep_range, 365 * 3, 'cls', 'd', 'acc', 'nr')
        feat_map.update(feat)

        feats.append(feat_map)

    feat_df = pl.DataFrame(feats)
    feat_df.write_parquet(feat_save_path)
    return feat_save_path


class FeatureProcessor:
    """统一特征处理器"""

    def __init__(self, config: dict | str | None = None):
        """
        初始化特征处理器

        Args:
            config: 配置字典或配置文件路径。
                   如果是字符串，则当作 json 文件路径加载。
                   如果是 None，使用默认配置。
                   配置格式：
                   {
                       "enum_file": "test_data/enum_data.json",
                       "key_map_file": "query_classify_map.pkl",
                       "output_dir": "output"
                   }
        """
        # 加载配置
        logger.info(f'Init config: {config}')
        if config is None:
            self.config = {
                "enum_file": "test_data/enum_data.json",
                "key_map_file": None,
                "output_dir": "output"
            }
        elif isinstance(config, str):
            self.config = load_json(config)
            if self.config is None:
                raise ValueError(f"Failed to load config from {config}")
        else:
            self.config = config

        # 加载枚举数据
        enum_file = self.config.get("enum_file", "test_data/enum_data.json")
        enum_data = load_json(enum_file)
        if enum_data is None:
            raise ValueError(f"Failed to load enum data from {enum_file}")
        self.enum_data = enum_data
        self.enum_map = {item['key']: item for item in self.enum_data}

        self.col_map = {
            'meg': [
                'mobile_md5',
                'gender', 'gender_weight',
                'age', 'age_weight',  'agepoint', 'agepoint_weight', 
                'constellation', 'constellation_weight',
                'life_stage', 'life_stage_weight', 'property', 'property_weight',
                'trade', 'trade_weight', 'educational', 'educational_weight',
                'job', 'job_weight', 'income', 'income_weight',
                'consumption', 'consumption_weight', 'marriage', 'marriage_weight',
                'catering_expense', 'catering_expense_weight', 'social_level_tag',
                'interest_attention', 'device', 'special_group', 'app_list',
                'date'],
                #'mobile_prefix', 'province', 'city', 'isp', 'date'],
            'mobile': ['mobile_md5', 'mobile_prefix', 'province', 'city', 'isp', 'date'],
            'search': ['mobile_md5', 'search', 'date'],
            'feed': ['mobile_md5', 'feed', 'date'],
            'baijiahao': ['mobile_md5', 'baijiahao', 'date']
        }

        self.id_name = config.get('id_name', 'mobile_md5')

        self.chunk_size = config.get('max_chunk_size', 100000)

        self.classify_path_map = config['classify_path']
        set_classify_paths(
            app_path=config['classify_path'].get('app_classify_path'),
            bjh_path=config['classify_path'].get('bjh_classify_path')
        )

    def _get_enum_values(self, key: str) -> list | None:
        """获取指定键的枚举值列表。

        Args:
            key: 枚举键名，如 "性别"、"年龄" 等

        Returns:
            枚举值列表，如果键不存在则返回 None
        """
        enum_item = self.enum_map.get(key)
        return enum_item['value'] if enum_item else None

    def _get_key_map(self, key_map: dict | str | None = None) -> dict:
        """
        获取键值映射字典

        Args:
            key_map: 可以是 dict、文件路径或 None
                    如果是 None，从 config 中读取并加载

        Returns:
            键值映射字典
        """
        if key_map is None:
            if self._key_map is not None:
                return self._key_map
            # 尝试从配置加载
            key_map_file = self.config.get("key_map_file")
            if key_map_file:
                return load_pickle(key_map_file)
            return {}
        elif isinstance(key_map, str):
            return load_pickle(key_map)
        else:
            return key_map

    def process_feature(self, task_id, data_info):
        """处理特征的主入口函数。

        根据配置处理指定的特征类型（MEG、搜索、百家号等），支持并行处理。

        Args:
            task_id: 任务标识ID，用于日志记录
            data_info: 数据信息字典，包含：
                - mid_data_dir: 中间数据保存目录
                - vec_data_dir: 特征向量保存目录
                - default_date: 默认日期字符串
                - label_path: 标签文件路径（可选）
                - features: 需要处理的特征类型列表，如 ['meg', 'search', 'bjh']

        Raises:
            无异常，失败时记录错误日志

        Note:
            - 数据会按chunk_size分块并行处理
            - 支持多进程并行计算（使用ProcessPoolExecutor）
            - 会自动去重用户ID
            - 处理顺序：数据预处理 -> MEG特征 -> 搜索特征 -> 百家号特征
        """
        t0 = time.perf_counter()

        log_prefix = f'[{task_id}]|[PROCESS_FEATURE]|'
        logger.info(f'{log_prefix} Beging processing feature ......')

        try:
            mid_save_dir = data_info['mid_data_dir']
            vec_save_dir = data_info['vec_data_dir']
            os.makedirs(mid_save_dir, exist_ok=True)
            os.makedirs(vec_save_dir, exist_ok=True)
        except Exception as error:
            logger.opt(exception=True).error(
                "{} Failed to create target directories: {}", log_prefix, error
            )
            raise

        t1 = time.perf_counter()

        try:
            # process meg feature
            if 'meg' in data_info['features']:
                logger.info(f'{log_prefix} Begin processing meg feature')
                meg_mid_dir = os.path.join(mid_save_dir, 'meg')
                meg_vec_dir = os.path.join(vec_save_dir, 'meg')
                os.makedirs(meg_mid_dir, exist_ok=True)
                os.makedirs(meg_vec_dir, exist_ok=True)
                file_names = [os.path.join(meg_mid_dir, name) for name in os.listdir(meg_mid_dir)]

                user_ids = []
                with concurrent.futures.ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context('spawn')) as exe:
                    tasks = []
                    for chunk_id, chunk_path in enumerate(file_names):
                        tasks.append(exe.submit(
                            preprocess_meg_feature,
                            task_id,
                            chunk_id,
                            chunk_path,
                            self.enum_data,
                            meg_mid_dir,
                            meg_vec_dir
                        ))

                    for i, task in enumerate(concurrent.futures.as_completed(tasks)):
                        result = task.result()
                        user_ids += result
                        st = time.perf_counter()
                        logger.info(f'{log_prefix} Part=[{i}/{len(tasks)}], tnum={len(user_ids)}, Cost={st - t1:.2f}s')
            t2 = time.perf_counter()
            logger.info(f'{log_prefix} Finish processing meg feature, Cost={t2 - t1:.2f}s')

            # process search feature
            if 'search' in data_info['features']:
                se_mid_dir = os.path.join(mid_save_dir, 'search')
                se_vec_dir = os.path.join(vec_save_dir, 'search')
                os.makedirs(se_mid_dir, exist_ok=True)
                os.makedirs(se_vec_dir, exist_ok=True)
                file_names = [os.path.join(se_mid_dir, name) for name in os.listdir(se_mid_dir)]
                logger.info(file_names)
                logger.info(se_mid_dir)

                with concurrent.futures.ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context('spawn')) as exe:
                    tasks = []
                    for chunk_id, chunk_path in enumerate(file_names):
                        tasks.append(exe.submit(
                            preprocess_search_feature,
                            task_id,
                            chunk_id,
                            chunk_path,
                            self.enum_map,
                            se_mid_dir,
                            se_vec_dir
                        ))
                    for task in concurrent.futures.as_completed(tasks):
                        task.result()
            t3 = time.perf_counter()
            logger.info(f'{log_prefix} Finish processing search feature, Cost={t3 - t2:.2f}s')

            if 'bjh' in data_info['features']:
                bjh_mid_dir = os.path.join(mid_save_dir, 'bjh')
                bjh_vec_dir = os.path.join(vec_save_dir, 'bjh')
                os.makedirs(bjh_mid_dir, exist_ok=True)
                os.makedirs(bjh_vec_dir, exist_ok=True)

                file_names = [os.path.join(bjh_mid_dir, name) for name in os.listdir(bjh_mid_dir)]
                # func test
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=5,
                    mp_context=mp.get_context('spawn'),
                    initializer=init_worker,
                    initargs=(
                        self.classify_path_map.get('app_classify_path'),
                        None,
                        self.classify_path_map['bjh_classify_path'],
                    )
                ) as exe:
                #with concurrent.futures.ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context('spawn')) as exe:
                    tasks = []
                    for chunk_id, chunk_path in enumerate(file_names):
                        tasks.append(exe.submit(
                            preprocess_bjh_feature,
                            task_id,
                            chunk_id,
                            chunk_path,
                            self.enum_map,
                            bjh_mid_dir,
                            bjh_vec_dir
                        ))
                    for idx, task in enumerate(concurrent.futures.as_completed(tasks)):
                        cur_data = task.result()
            t4 = time.perf_counter()
            logger.info(f'{log_prefix} Finish processing baijiahao feature, Cost={t4 - t3:.2f}s')

        except Exception as error:
            logger.opt(exception=True).error(
                "{} Failed to process features: {}", log_prefix, error
            )
            raise

        t1 = time.perf_counter()
        logger.info(f'{log_prefix} Finish processing feature, Cost={t1 - t0:.2f}')

    def merge_feature(self, task_id, data_info):
        """
        合并多个特征文件并按批次输出为分块的 parquet 文件

        该方法将多个特征目录下的 parquet 文件合并为一个统一的数据集，
        采用分批处理策略以避免内存溢出。支持基于标签文件或首个特征文件
        确定全量 ID 列表，并通过 left join 保证数据完整性。

        Args:
            task_id (str): 任务标识符，用于日志追踪
            data_info (dict): 数据配置字典，包含以下字段：
                - save_dir (str): 合并后文件的输出目录
                - features (list[str]): 待合并的特征名称列表
                - data_dir (str): 特征文件所在的根目录
                - label_path (str, optional): 标签文件路径，用于确定 ID 列表

        Returns:
            None: 结果直接写入 save_dir 目录下的分块 parquet 文件

        Note:
            输出文件命名格式为 chunk_00000.parquet, chunk_00001.parquet 等
            使用 zstd 压缩以平衡存储空间和读写性能
        """

        log_prefix = f'[{task_id}]|[MERGE_FEATURE]|'
        logger.info(f'{log_prefix} Beging merging feature')

        def get_feature_files(data_dir, feat_name):
            """获取特征目录下的所有 parquet 文件路径"""
            feat_dir = os.path.join(data_dir, feat_name)
            # 使用 glob 匹配，比 listdir 手写更稳健
            pattern = os.path.join(feat_dir, "*.parquet")
            files = sorted(glob.glob(pattern))
            if not files:
                logger.warning(f"No parquet files found in {feat_dir}")
            return files
        
        def choose_best_batch_size(
            total_users: int,
            min_bs: int = 300_000,
            max_bs: int = 600_000,
            step: int = 50_000,
        ):
            best = None
        
            for bs in range(min_bs, max_bs + 1, step):
                num_chunks = math.ceil(total_users / bs)
                last_chunk_size = total_users - bs * (num_chunks - 1)
        
                score = (num_chunks, -last_chunk_size)
                # chunk 数越少越好，last_chunk 越大越好
        
                if best is None or score < best[0]:
                    best = (score, bs, num_chunks, last_chunk_size)
        
            _, batch_size, num_chunks, last_chunk_size = best
            return batch_size, num_chunks, last_chunk_size
    
        # 解析参数，兼容原本的 sys.argv 传参方式
        
        t0 = time.perf_counter()
        
        os.makedirs(data_info['save_dir'], exist_ok=True)
    
        feat_names = data_info['features']
        logger.info(f"{log_prefix} Processing features: {feat_names}")
        # ---------------------------------------------------------
        # 步骤 1: 确定全量 ID 列表 (The Driver)
        # ---------------------------------------------------------
        unique_ids_df = None
        label_map = dict()
        weight_map = dict()
        if data_info['label_path']:
            label_data = load_json(data_info['label_path'])
            if label_data:
                #for item in label_data:
                #    item['date'] = str(item['date']).split(' ')[0].replace('-', '')
                #    item['timestamp'] = datetime.strptime(item['date'], '%Y%m%d').timestamp()
                #label_map = {item[self.id_name]: item for item in label_data}
                for k, item in label_data.items():
                    item['date'] = str(item['date']).split(' ')[0].replace('-', '')
                    item['timestamp'] = datetime.strptime(item['date'], '%Y%m%d').timestamp()
                    label_map[k] = item
        # 构建标签映射，用于在合并特征时把 target 字段一并合入
        labels_df = None
        if label_map:
            unique_ids_df = pl.DataFrame({self.id_name: list(label_map.keys())})
            labels_df = pl.DataFrame({
                self.id_name: list(label_map.keys()),
                'target': [item.get('label') for item in label_map.values()],
            })
        else:
            first_feat = feat_names[0]
            tmp_files = get_feature_files(data_info['data_dir'], feat_names[0])
            # 惰性扫描所有文件，只选 id 列，去重
            lazy_scan = pl.scan_parquet(tmp_files).select(self.id_name).unique()
            unique_ids_df = lazy_scan.collect()
        
        total_users = unique_ids_df.height
        logger.info(f"{log_prefix} Total unique users to process: {total_users}")
    
        # ---------------------------------------------------------
        # 步骤 2: 准备 Lazy Scans (并不真正加载数据)
        # ---------------------------------------------------------
        feat_lazy_map = {}
        for feat in feat_names:
            files = get_feature_files(data_info['data_dir'], feat)
            # scan_parquet 支持传入文件列表，自动处理 concat
            feat_lazy_map[feat] = pl.scan_parquet(files)
    
        # ---------------------------------------------------------
        # 步骤 3: 分块处理 (Batch Processing)
        # ---------------------------------------------------------
        # 这里的 chunk_size 是处理时的批大小，避免 OOM
        # 建议设置: 10w - 50w，取决于你的特征列宽（Embedding 维度）
        # process_batch_size = 500000 
        
        # # 将全量 ID 转为 Lazy 以便切片，虽然它已经在内存里了，但为了统一逻辑
        # # 实际上直接切片 DataFrame 即可
        
        # num_chunks = math.ceil(total_users / process_batch_size)
        process_batch_size, num_chunks, _ = choose_best_batch_size(total_users, min_bs=500000, max_bs=1000000)
        logger.info(f"{log_prefix} Split into {num_chunks} chunks for processing...")
    
        for i in range(num_chunks):
            chunk_t0 = time.perf_counter()
            offset = i * process_batch_size
    
            # 3.1 获取当前批次的 ID
            current_ids = unique_ids_df.slice(offset, process_batch_size)
            logger.info(f"{log_prefix} Chunk {i + 1}/{num_chunks}: Processing {current_ids.height} IDs")
    
            # 3.2 依次预过滤并 join 每个特征（保证结果一致性）
            chunk_result = current_ids
    
            try:
                for feat in feat_names:
                    # 预过滤：只读取当前 chunk 需要的 ID
                    feat_filtered = (
                        feat_lazy_map[feat]
                        .join(current_ids.lazy().select(self.id_name), on=self.id_name, how="inner")
                        .collect(streaming=True)
                    )
    
                    feat_filtered = feat_filtered.unique(
                        subset=[self.id_name],
                        keep="first",
                        maintain_order=False
                    )
                  
                    # Left join 保证所有 current_ids 都保留
                    chunk_result = chunk_result.join(feat_filtered, on=self.id_name, how="left")
    
                    # 立即释放内存
                    del feat_filtered
                    gc.collect()

                # 3.3 合并 target 标签字段
                if labels_df is not None:
                    chunk_result = chunk_result.join(
                        labels_df, on=self.id_name, how="left"
                    )

                # 3.4 保存
                if chunk_result.height > 0:
                    save_path = f"{data_info['save_dir']}/chunk_{i:05d}.parquet" # 使用 padding 方便排序
                    # 使用 zstd 压缩，平衡速度和体积
                    chunk_result.write_parquet(save_path, compression='zstd')
                    logger.info(f"{log_prefix} Saved {save_path}, shape={chunk_result.shape}")
                
            except Exception as e:
                logger.error(f"Error processing chunk {i}: {e}")
                # 即使出错也继续尝试下一个 chunk，或者根据需求 raise
                raise e
            
            # 3.5 清理与监控
            del chunk_result
            gc.collect()
            
            cost = time.perf_counter() - chunk_t0
            logger.info(f"{log_prefix} Processed chunk {i + 1}/{num_chunks} in {cost:.2f}s")
    
        logger.info(f"{log_prefix} Finish merging features. Total time: {time.perf_counter() - t0:.2f}s")
        logger.info(f"{log_prefix} Output directory: {data_info['save_dir']}")
    

def example_usage():
    """特征处理器使用示例。

    展示如何初始化和使用FeatureProcessor来处理各类特征。

    示例内容包括：
    - 方式1：使用默认配置初始化
    - 方式2：通过config字典初始化
    - 方式3：通过config文件初始化
    - 处理MEG类别特征
    - 处理搜索特征
    - 处理场景特征

    Note:
        此函数包含注释示例代码，需要根据实际数据路径取消注释后运行
    """

    # ========== 方式 1: 使用默认配置 ==========
    # processor = create_processor()

    # ========== 方式 2: 通过 config 字典初始化 ==========
    config = {
        "enum_file": "test_data/enum_data.json",
        "key_map_file": "query_classify_map.pkl",
        "output_dir": "output",
        # MEG 特征配置
        "meg_cate_features": ["gender", "age", "constellation"],
        "meg_multihot_features": ["group"],
        "meg_multifloat_features": ["device/brand", "device/operate"],
        # Search 特征配置
        "search_feature_configs": [
            {
                "count_key": "兴趣检索",
                "time_range": [0, 1, 2, 3, 4, 5, 6, 7],
                "time_type": "w",
                "key_type": "cls",
                "count_type": "sep",
                "norm_type": "tr",
                "count_time": True,
            }
        ],
        # Scene 特征配置
        "scene_feature_configs": [
            {
                "count_key": "兴趣检索/投顾语义",
                "time_range": [0, 1, 2, 3, 4, 5, 6, 7],
                "time_type": "w",
                "key_type": "cls",
                "count_type": "acc",
                "norm_type": "nr",
                "count_time": True,
            }
        ]
    }
    processor = FeatureProcessor(config)

    # ========== 方式 3: 通过 config 文件初始化 ==========
    # processor = create_processor(config="config/feature_config.json")

    # ========== 示例 1: 处理 MEG 类别特征 ==========
    # df = pl.scan_parquet('test_data/union_sample.parquet')
    # from process_utils import process_raw_meg
    # df = process_raw_meg(df)

    # 单个特征
    # cat_df = processor.process_cate_feature(df, 'gender')
    # cat_df.sink_parquet('output/gender.parquet')

    # 批量处理（从 config 读取特征列表）
    # results = processor.process_meg_features(df)
    # for name, df in results.items():
    #     df.sink_parquet(f'{output_dir}/{name}.parquet')

    # ========== 示例 2: 处理搜索特征 ==========
    # df = pl.scan_parquet('search_sample.parquet')
    # from process_utils import preprocess_raw_search, merge_user_date
    # default_t = datetime.strptime('20260424', '%Y%m%d').timestamp()
    # df = merge_user_date(df, 'mobile_md5', None, default_t)
    # df = df.select(['mobile_md5', 'search', 'date'])
    # df = preprocess_raw_search(df, valid_window=30)

    # 从 config 读取特征配置
    # result_df = processor.process_search_features(df)
    # result_df.write_parquet('output/search.parquet')

    # 或者传入自定义配置
    # custom_configs = [
    #     {
    #         'count_key': '兴趣检索',
    #         'time_range': [0, 7, 14, 31],
    #         'time_type': 'd',
    #         'key_type': 'cls',
    #         'count_type': 'sep',
    #         'norm_type': 'nr',
    #         'count_time': True,
    #         'count_cover': True,
    #     }
    # ]
    # result_df = processor.process_search_features(df, custom_configs)

    # ========== 示例 3: 处理场景特征 ==========
    # df = pl.scan_parquet('search_sample.parquet')

    # 从 config 读取 key_map 和特征配置
    # result_df = processor.process_scene_features(df)
    # result_df.write_parquet('output/scene.parquet')

    # 或者只传入 key_map 文件路径
    # result_df = processor.process_scene_features(df, key_map="path/to/key_map.pkl")

    # 或者传入自定义 key_map 和配置
    # custom_key_map = {...}
    # result_df = processor.process_scene_features(df, custom_key_map, custom_configs)

    pass


if __name__ == "__main__":
    example_usage()

