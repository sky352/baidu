#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Bos file uploader
"""
import os
import json
import logging  # 导入Python标准库logging
import sys

from app.utils.paths import THIRD_PARTY_DIR

if str(THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_DIR))

from baidubce.auth.bce_credentials import BceCredentials
from baidubce.bce_client_configuration import BceClientConfiguration
from baidubce.services.bos.bos_client import BosClient

# 替换原有utils的get_logger()，配置极简日志（仅控制台输出）
logging.basicConfig(
    level=logging.INFO,  # 日志级别，INFO及以上级别（WARNING、ERROR）都会输出
    format="%(asctime)s - %(levelname)s - %(message)s",  # 日志格式（时间、级别、内容）
    datefmt="%Y-%m-%d %H:%M:%S"  # 时间格式
)
logger = logging.getLogger(__name__)  # 创建日志实例，等效于原来的get_logger()


class BosManager(object):
    """
    Bos utils
    """
    def __init__(self, ak, sk, host, bucket, obj_prefix):
        self.ak = ak
        self.sk = sk
        self.host = host
        self.bucket = bucket
        self.obj_prefix = obj_prefix

    def put_data(self, obj, data):
        """
        Put data to bos
        """
        true_obj = os.path.join(self.obj_prefix, obj)
        try:
            config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                            endpoint=self.host)
            bos_client = BosClient(config)
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=False)
            bos_client.put_object_from_string(self.bucket, true_obj, data)
            return 0, "success"
        except Exception as e:
            msg = "Failed to upload to {}, err_msg={}".format(true_obj, e)
            logger.error(msg)  # 原有用法不变，直接使用
            return -1, msg

    def put_file(self, obj, file_path):
        """
        Put local file to bos
        """
        true_obj = os.path.join(self.obj_prefix, obj)
        try:
            config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                            endpoint=self.host)
            bos_client = BosClient(config)
            bos_client.put_object_from_file(self.bucket, true_obj, file_path)
            return 0, "success"
        except Exception as e:
            msg = "Failed to upload to {}, err_msg={}".format(true_obj, e)
            logger.error(msg)
            return -1, msg

    def get_data(self, obj):
        """
        Get data from bos
        """
        true_obj = os.path.join(self.obj_prefix, obj)
        try:
            config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                            endpoint=self.host)
            bos_client = BosClient(config)
            data = bos_client.get_object_as_string(self.bucket, true_obj)
            data = json.loads(data)
            return 0, 'success', data
        except Exception as e:
            msg = 'Failed to download from {}, err_msg={}'.format(true_obj, e)
            logger.warning(msg)  # 原有用法不变，直接使用
            return -1, msg, ''

    def get_data_and_dump(self, objs, save_dir):
        """
        Get data from bos
        """
        os.makedirs(save_dir, exist_ok=True)
        file_paths = []
        keep_urls, prob_urls = [], []
        for obj in objs:
            true_obj = os.path.join(self.obj_prefix, obj)
            filename = os.path.basename(obj)
            file_path = os.path.join(save_dir, filename)
            try:
                config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                                endpoint=self.host)
                bos_client = BosClient(config)

                bos_client.get_object_to_file(self.bucket, true_obj, file_path)
                file_paths.append(file_path)
                keep_urls.append(obj)
            except Exception as e:
                msg = 'Failed to download from {}, err_msg={}'.format(true_obj, e)
                logger.warning(msg)  # 原有用法不变，直接使用
                prob_urls.append(obj)
        return file_paths, keep_urls, prob_urls 

    def get_url(self, obj):
        """
        Get url for obj
        """
        url = 'https://{}/{}/{}'.format(self.host, self.bucket, os.path.join(self.obj_prefix, obj))
        return url
