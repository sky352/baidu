"""
Load file utils
"""
import os
import sys
import json
import orjson
import csv
import pickle
import pandas as pd
import argparse
from loguru import logger
import jieba

from utils.bos_utils import BosManager


def run_pipeline(args):

    ak = os.environ['bosAK']
    sk = os.environ['bosSK']
    bucket = os.environ['bosBucket']
    host = os.environ['bosHost']

    bos_man = BosManager(ak, sk, host, bucket, '')

    feat_names = args['feat_name'].split(',')

    save_dir = args['save_dir']

    for idx, feat_name in enumerate(feat_names):
        # 支持 feat_name:dir_name 格式自定义目录名
        if ':' in feat_name:
            feat_name, dir_name = feat_name.split(':', 1)
        else:
            dir_name = feat_name
        logger.info('Processing feat={}, dir={}, [{}/{}]'.format(feat_name, dir_name, idx + 1, len(feat_names)))

        feat_save_dir = os.path.join(args['save_dir'], dir_name)
        if not os.path.exists(feat_save_dir):
            os.makedirs(feat_save_dir)

        bos_paths = args['{}_path'.format(feat_name)].split(',')
        for bos_path in bos_paths:
            if not bos_path:
                continue
            status, msg, objs = bos_man.get_objs(bos_path)
            # 保留子目录结构：以bos_path为前缀计算相对路径
            for obj in objs:
                rel_path = os.path.relpath(obj, bos_path) if obj.startswith(bos_path) else os.path.basename(obj)
                local_path = os.path.join(feat_save_dir, rel_path)
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                if os.path.exists(local_path):
                    continue
                try:
                    from baidubce.bce_client_configuration import BceClientConfiguration
                    from baidubce.auth.bce_credentials import BceCredentials
                    from baidubce.services.bos.bos_client import BosClient
                    config = BceClientConfiguration(credentials=BceCredentials(bos_man.ak, bos_man.sk), endpoint=bos_man.host)
                    bos_client = BosClient(config)
                    bos_client.get_object_to_file(bos_man.bucket, obj, local_path)
                except Exception as e:
                    logger.warning(f'Failed to download {obj}: {e}')
            logger.info('Finish download {} to {}'.format(bos_path, feat_save_dir))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_id", type=str, default="", required=False)
    parser.add_argument("--feat_name", type=str, default="", required=False)
    parser.add_argument("--meg_path", type=str, default="", required=False)
    parser.add_argument("--search_path", type=str, default="", required=False)
    parser.add_argument("--feed_path", type=str, default="", required=False)
    parser.add_argument("--bjh_path", type=str, default="", required=False)
    parser.add_argument("--save_dir", type=str, default="out_data", required=False)

    logger.add(
        os.path.join("./log", "download.log"),
        rotation="100 MB",
        level="INFO"
    )
    args = parser.parse_args()
    args = vars(args)

    run_pipeline(args)
