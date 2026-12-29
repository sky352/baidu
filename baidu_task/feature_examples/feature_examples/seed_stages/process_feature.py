# -*- coding: utf-8 -*-
"""
Feature processing pipeline module for data transformation and vectorization.

This module provides the main entry point for processing feature data, including:
- Raw data loading and preprocessing
- Feature extraction and transformation
- Vector generation for ML models

The pipeline supports multiple data types (meg, search, feed, bjh, union) and uses
Parquet format for efficient intermediate data storage with Snappy compression.

Environment Requirements:
    - multiprocessing spawn mode required for process isolation

Usage:
    python process_feature.py \
      --data_id=video-test \
      --data_type=meg,search \
      --save_data_dir=out_data \
      --default_date=20251225 \
      --scene=short_video
"""
from __future__ import annotations
import argparse
import multiprocessing
import os
import uuid

from features.feature_processor import FeatureProcessor

from loguru import logger


def run_cal_features(args):
    """
    Example:
        >>> args = {
        ...     'scene': 'short_video',
        ...     'data_id': 'video-test',
        ...     'save_root_dir': './out_data',
        ...     'id_name': 'mobile_md5',
        ...     'label_path': './data/labels.json',
        ...     'data_type': 'meg,search',
        ...     'default_date': '20251225'
        ... }
        >>> run_pipeline(args)
    """

    task_id = args['task_id']
    if not task_id:
        task_id = "{}".format(uuid.uuid4().hex)

    save_data_dir = os.path.join(args['save_root_dir'], task_id)
    mid_vec_data_dir = os.path.join(save_data_dir, 'sep_vec_data')
    merge_vec_data_dir = os.path.join(save_data_dir, 'vec_data')

    # Resolve classify map paths. Default to files inside the raw data dir so the
    # pipeline is independent of the current working directory.
    app_classify_path = args.get('app_classify_path') or os.path.join(
        args['data_dir'], 'app_classify_map.json')
    bjh_classify_path = args.get('bjh_classify_path') or os.path.join(
        args['data_dir'], 'bjh_classify_map.json')

    config = {
        'enum_file': args['feat_setting_file'],
        'id_name': args['id_name'],
        'max_chunk_size': 50000,
        'classify_path': {
            'app_classify_path': app_classify_path,
            'bjh_classify_path': bjh_classify_path,
        }
    }
    data_processor = FeatureProcessor(config)

    logger.info("=" * 60)
    logger.info(" Processing Raw data (Parquet)")
    logger.info("=" * 60)

    process_settings = {
        'label_path': args['label_path'],
        'mid_data_dir': args['data_dir'],
        'vec_data_dir': f'{mid_vec_data_dir}',
        'default_date': args['default_date'],
        'search_valid_duration': 30,
        'features': args['data_type'].split(','),
    }
    data_processor.process_feature(task_id, process_settings)

    merge_settings = {
        'label_path': args['label_path'],
        'split_path': args['split_path'],
        'features': process_settings['features'],
        'data_dir': f'{mid_vec_data_dir}',
        'save_dir': f'{merge_vec_data_dir}',
    }
    
    data_processor.merge_feature(task_id, merge_settings)

    logger.info("=" * 60)
    logger.info(" Pipeline 完成")
    logger.info("=" * 60)

    return merge_vec_data_dir


def parse_args():
    parser = argparse.ArgumentParser(description='Tougu feature processing pipeline (Parquet)')
    parser.add_argument("--task_id", type=str, default="",
                        help="任务 ID，留空则自动生成 uuid")
    parser.add_argument("--data_type", type=str, default="meg,search",
                        help="处理的数据类型，逗号分隔，例如 meg,search,bjh")
    parser.add_argument("--save_root_dir", type=str, default="output",
                        help="特征产出根目录，最终写入 <save_root_dir>/<task_id>/")
    parser.add_argument("--data_dir", type=str, default="tougu_raw_data",
                        help="原始 parquet 数据目录")
    parser.add_argument("--id_name", type=str, default="mobile_md5",
                        help="用户 ID 字段名")
    parser.add_argument("--default_date", type=str, default="",
                        help="默认日期 (格式: YYYYMMDD)")
    parser.add_argument("--feat_setting_file", type=str, default=None,
                        help="特征枚举配置，默认 <data_dir>/feat_settings.json")
    parser.add_argument("--label_path", type=str, default=None,
                        help="用户标签文件，默认 <data_dir>/user_map.json")
    parser.add_argument("--split_path", type=str, default=None,
                        help="train/val/test 切分文件，默认 <data_dir>/split_data.json")
    return parser.parse_args()


if __name__ == '__main__':
    # 必须在 main 块顶部设置 spawn 模式
    multiprocessing.set_start_method('spawn', force=True)

    logger.add(
        os.path.join("./log", "process_feature.log"),
        rotation="100 MB",
        level="INFO"
    )

    cli_args = vars(parse_args())
    data_dir = cli_args['data_dir']
    args = {
        'task_id': cli_args['task_id'],
        'save_root_dir': cli_args['save_root_dir'],
        'data_dir': data_dir,
        'id_name': cli_args['id_name'],
        'default_date': cli_args['default_date'],
        'feat_setting_file': cli_args['feat_setting_file'] or os.path.join(data_dir, 'feat_settings.json'),
        'label_path': cli_args['label_path'] or os.path.join(data_dir, 'user_map.json'),
        'split_path': cli_args['split_path'] or os.path.join(data_dir, 'split_data.json'),
        'data_type': cli_args['data_type'],
    }

    out_dir = run_cal_features(args)
    logger.info(f"Merged feature dir: {out_dir}")
