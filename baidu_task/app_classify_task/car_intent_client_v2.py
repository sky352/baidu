#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
用户query意向分析脚本
python car_intent_client.py \
    --input "https://bj.bcebos.com/acg-algo/user/tangxin/tmp/dingtang_0302.json"
"""
import os
import sys
import json
import time
import argparse
import requests
from typing import List, Optional
import ssl
import urllib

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
            bos_client.put_object_from_string(self.bucket, true_obj, data)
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


def load_json(filename):
    """
    Read json file
    """
    try:
        with open(filename, 'r', encoding='utf8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        logger.error('Read JsonFile={} failed, err_msg={}'.format(filename, e))
        raise e


def cancel_task(url: str, task_id: str) -> dict:
    """取消异步任务
    url = f"{GATEWAY_URL}/cancel/{task_id}"
    """
    code, result, err_msg = 0, None, ""
    try:
        resp = requests.post(url, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        err_msg = f'Fail to request service, err_msg={e}'
        code = -1
    return code, result, err_msg
    return resp.json()


def send_request(log_id, url, body, headers, auth=None, method='POST'):
    """
    Send http request
    """
    err_msg = ""
    for retry in range(3):
        try:
            data = json.dumps(body)
            response = requests.request(method, url, data=data, headers=headers, auth=auth)
            results = json.loads(response.text)
            return 0, results, ""
        except Exception as e:
            logger.error(f'[{log_id}]| Fail to Request {url}, retry={retry}, err_msg={e}')
            err_msg = str(e)
            time.sleep(1 + retry)
    return -1, None, err_msg


def download_url(log_id, url, save_dir):
    """Download one thumbnail url

    Args:
        thumbnail_url: url to be downloaded
        save_dir: path to save image
    Returns:
        thumbnail and its download status
    """
    context = ssl._create_unverified_context()
    save_name = None
    for retry in range(3):
        try:
            file_name = os.path.basename(url.split('?')[0])
            save_name = os.path.join(save_dir, file_name)
            if os.path.exists(save_name):
                msg = "success"
            else:
                fret = urllib.request.urlopen(url, timeout=3, context=context)
                CHUNK = 16 * 1024
                with open(save_name, "wb") as f:
                    while True:
                        chunk = fret.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)

                msg = "success"
            break
        except Exception as e:
            time.sleep(0.5)
            msg = f"[{log_id}]| Fail to download {url}, err_msg={e}"
            logger.error(msg)
    return save_name, msg


def postprocess(log_id, scene, file_name):
    """
    Merge querys by mobile
    """
    data = load_json(file_name)
    if scene == 'car':
        data_map = dict()
        for item in data:
            print(item)
            m = item['mobile']
            data_map.setdefault(m, [])
            data_map[m].append(item)

        new_data = []
        for k, v in data_map.items():
            cur_res = [q for q in v if q.get('result', None)]
            intents = [q['result']['购买意向'] for q in cur_res]
            new_data.append({
                'mobile': k,
                'querys': [q['query'] for q in cur_res],
                'high_num': intents.count('高购买意向'),
                'low_num': intents.count('低购买意向'),
                'buy_num': intents.count('已购车'),
            })
        new_data.sort(key=lambda x: (-x['high_num'], -x['low_num']))

        data = [item for item in new_data if not item['buy_num']]
    else:
        logger.error(f'[{log_id}]| Fail to postprocess, not implemented {scene}')

    return data


class IntentClassifyManagger():
    """
    IntentClassifyManagger
    """
    def __init__(self, ):

        self.bos_man = BosManager(
            os.getenv('bosAK'),
            os.getenv('bosSK'),
            "bj.bcebos.com",
            os.getenv('bucket'),
            "intent_classify"
        )

        #self.GATEWAY_URL = os.getenv("GATEWAY_URL", "http://10.55.99.44:8002")
        self.GATEWAY_URL = os.getenv("GATEWAY_URL", "http://gajl-sys-rpm124alh2md.gajl:8002")
        
        self.save_dir = 'tmp'
        self.max_retrys = 20
        self.interval = 100

    def run_pipeline(self, log_id, scene, input_file_url):
        """
        input format:
        [
            {
                "mobile": 1x,
                "query": "xxx",
                "day": 20260301
            },
            ...
        ]
        
        output format:
        [
            {
                "mobile": 1x,
                "query": "xxx",
                "day": 20260301
                "result": {"购买意向": "高购买意向", "判断理由": "..."}
            }
            ...
        }
        ]

        create_task: f"{GATEWAY_URL}/async_submit"
        """
        t0 = time.perf_counter()
        logger.info(f'[{log_id}]| Beging run pipeline...')
        output = []
        try:
            save_dir = os.path.join(self.save_dir, log_id)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            headers = {"Content-Type": "application/json"}

            # Step1: create task
            submit_url = f"{self.GATEWAY_URL}/async_submit"
            payload = {
                "industry": scene,
                "input_url": input_file_url
            }
            code, response, err_msg = send_request(log_id, submit_url, payload, headers)
            if code != 0:
                logger.error(f"[{log_id}]| Fail to request create_task, {err_msg}")
                return -1, err_msg
            
            if not response.get("ok", ""):
                logger.error(f"[{log_id}]| Fail to create task, {err_msg}")
                return -2, err_msg

            # Step2: get result
            task_id = response["task_id"]
            poll_url = f"{self.GATEWAY_URL}/get/{task_id}"
            result = None
            retry = 0
            while True:
                try:
                    resp = requests.get(poll_url, timeout=30).json()
                    status = resp.get("status")
                
                    if status == "done":
                        result = resp
                        break
                    elif status == "failed":
                        logger.error(f'[{log_id}]| Fail to run task status={task_id}, err_msg={resp}')
                        return -3, resp['error']
                except Exception as e:
                    logger.error(f'[{log_id}]| Fail to get task status={task_id}, err_msg={e}')
                    if retry == self.max_retrys - 1:
                        return -3, str(e)
                retry += 1
                #time.sleep(self.interval * retry)
                time.sleep(30)
                logger.info(retry)

            # Step3: parse result
            bos_urls = result.get('output_bos_urls', [])
            if not bos_urls:
                logger.error(f"[{log_id}]| No output_bos_urls in result")
                return -4, "empty output_bos_urls"
            result_url = bos_urls[-1]
            result, msg = download_url(log_id, result_url, save_dir)
            if not result:
                logger.error(f"[{log_id}]| Fail to download {result_url}, err_msg={msg}")
                return -4, msg
                
            keep_data = postprocess(log_id, scene, result)
            return keep_data
        except Exception as e:
            logger.error(f"[{log_id}]| Fail to run pipeline, err_msg={e}")
            return output, str(e)

        t1 = time.perf_counter()
        logger.info(f'[{log_id}]| Finish run pipeline, cost={t1 - t0}s')

        return output, ""
            

def test_service():

    url = 'https://bj.bcebos.com/acg-clgo/intent_dataset/test/car_test_input.json'
    man = IntentClassifyManagger()
    result = man.run_pipeline('tx_test', 'car', url)
    print(result)


if __name__ == "__main__":
    test_service()
