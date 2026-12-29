#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Bos file uploader
"""
import os
import json
from baidubce.auth.bce_credentials import BceCredentials
from baidubce.bce_client_configuration import BceClientConfiguration
from baidubce.services.bos.bos_client import BosClient

from loguru import logger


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
            print(data[:10])
            bos_client.put_object_from_string(self.bucket, true_obj, data)
            return 0, "success"
        except Exception as e:
            msg = "Failed to upload to {}, err_msg={}".format(true_obj, e)
            logger.error(msg)
            return -1, msg

    def get_objs(self, prefix):
        """
        """
        url = self.get_url(prefix)
        try:
            config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                            endpoint=self.host)
            bos_client = BosClient(config)
            response = bos_client.list_objects(self.bucket, prefix=prefix)
            objs = []
            for obj in response.contents:
                objs.append(obj.key)
         
            return 0, 'success', objs
        except Exception as e:
            msg = 'Failed to get list from {}, err_msg={}'.format(prefix, e)
            logger.warning('Failed to get list from {}, err_msg={}'.format(prefix, e))
            return -1,  msg, []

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
            logger.warning('Failed to download from {}, err_msg={}'.format(true_obj, e))
            return -1,  msg, ''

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
            if os.path.exists(file_path):
                continue
            try:
                config = BceClientConfiguration(credentials=BceCredentials(self.ak, self.sk),
                                                endpoint=self.host)
                bos_client = BosClient(config)

                bos_client.get_object_to_file(self.bucket, true_obj, file_path)
                file_paths.append(file_path)
                keep_urls.append(obj)
            except Exception as e:
                msg = 'Failed to download from {}, err_msg={}'.format(true_obj, e)
                logger.warning('Failed to download from {}, err_msg={}'.format(true_obj, e))
                prob_urls.append(obj)
        return file_paths, keep_urls, prob_urls 

    def get_url(self, obj):
        """
        Get url for obj
        """
        url = 'https://{}/{}/{}'.format(self.host, self.bucket, os.path.join(self.obj_prefix, obj))
        return url
