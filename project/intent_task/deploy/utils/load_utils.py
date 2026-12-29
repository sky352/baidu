"""
Load Data Script
"""
import os
import hashlib
import re
import orjson
import json
import pickle
import math
import time
import csv
import urllib.request
import pandas as pd
import ssl
import concurrent.futures
from collections import defaultdict
from loguru import logger

ssl._create_default_https_context = ssl._create_unverified_context


def load_txt(filename):
    data = []
    with open(filename, 'r', encoding='utf8') as f:
        for line in f.readlines():
            data.append(line.strip())
    return data


def save_txt(filename, data):
    with open(filename, 'w') as f:
        for item in data:
            f.write(item.strip() + '\n')
     


def load_json(filename):
    """
    Read json file
    """
    try:
        with open(filename, 'rb') as f:
            data = orjson.loads(f.read())
        #with open(filename, 'r', encoding='utf8') as f:
        #    data = json.load(f)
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


def save_pickle(filename, data):
    """
    Read pickle file
    """
    try:
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
    except Exception as e:
        logger.error('Save PickleFile={} failed, err_msg={}'.format(filename, e))
        raise e


def save_json(filename, data):
    """
    Save json file
    """
    try:
        with open(filename, 'w', encoding='utf8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error('Save JsonFile={} failed, err_msg={}'.format(filename, e))
        raise e


def load_jsonl(filename):
    """
    Load jsonl file
    """
    try:
        data = []
        with open(filename, 'r') as f:
            for line in f.readlines():
                item = json.loads(line)
                data.append(item)
        return data
    except Exception as e:
        logger.error('Save JsonFile={} failed, err_msg={}'.format(filename, e))
        raise e


def load_cache_data(cache_dir, prefix):
    """
    Read cache data
    """
    names = os.listdir(cache_dir)
    names = [name for name in names if name.startswith(prefix)]
    data = []
    for name in names:
        file_path = os.path.join(cache_dir, name)
        cur_data = load_pickle(file_path)
        data.extend(cur_data)
    return data


def parse_csv(filename, split_char='\t'):
    """
    Read csv data
    """
    data = []

    # use csv module
    #csv.field_size_limit(sys.maxsize)
    #with open(filename, "r", encoding="utf-8") as f:
    # with open(filename, "rb") as f:
    #     content = f.read().decode("utf-8").splitlines()
    #     reader = csv.reader(content, delimiter="\t")

    #     #reader = csv.DictReader(f, delimiter="\t")  # 返回字典格式数据
    #     cnt = 0
    #     for row in reader:
    #         #print(row.keys())
    #         try:
    #             data.append(row)
    #         except Exception as e:
    #             cnt += 1
    #             continue
    #         #break

    # use pandas module
    df = pd.read_csv(filename, sep=split_char, encoding="utf-8", on_bad_lines='skip')
    for index, row in df.iterrows():
        item = row.to_dict()
        item = {k: v if not pd.isna(v) else "" for k, v in item.items()}
        if 'USERID' in item and item['USERID']:
            item['USERID'] = str(int(float(item['USERID'])))
        #item = {k: v for k, v in item.items() if v}
        data.append(item)

    return data


def save_csv(file_path, data):

    try:
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
    except Exception as e:
        logger.error('Save CSVFile={} failed, err_msg={}'.format(filename, e))


def save_one_part(idx, cur_data, save_dir):
    """单个 part 写文件任务"""
    save_path = os.path.join(save_dir, f'part_{idx}.json')
    save_json(save_path, cur_data)
    return idx, save_path, cur_data


def save_user_data_seperate(save_dir, map_name, data, max_part_num, num_workers=10):
    """
    Save data to parts
    """
    part_tasks = []
    filenames = []
    name_map_data = []

    max_num = len(data) // max_part_num + 1
    # 创建线程池
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        for idx in range(0, len(data), max_part_num):
            cur_data = data[idx: idx + max_part_num]
            future = executor.submit(save_one_part, idx, cur_data, save_dir)
            part_tasks.append(future)

        # 逐个收集结果
        for i, future in enumerate(part_tasks, start=1):
            idx, save_path, cur_data = future.result()

            filenames.append(save_path)
            name_map_data.extend([
                {'mobile': item['user_info'][map_name], 'file_path': save_path}
                for item in cur_data
            ])

            logger.info(f"[PREPROCESS_SEARCH]| saving user_query_data part=[{i}/{max_num}]")

    save_json(os.path.join(save_dir, 'name_map.json'), name_map_data)
    return filenames


def download_url(url, save_dir):
    """
    Download and save url
    """
    names = os.listdir(save_dir)
    filename = os.path.basename(url).split('?')[0]
    file_path = os.path.join(save_dir, filename)
    if os.path.exists(file_path):
        return 0, file_path
    status = 0
    for retry in range(3):
        try:
            fret = urllib.request.urlopen(url, timeout=3) 
            chunk_size = 16384
            with open(file_path, 'wb') as f:
                while True:
                    chunk = fret.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
            return 0, file_path
        except Exception as e:
            time.sleep(0.5)
            status = 1
            logger.error("Download url={} failed, err_msg={}".format(url, e))

    return status, file_path


def download_urls(urls, save_dir):
    """
    Download and save urls
    """
    os.makedirs(save_dir, exist_ok=True)
    file_paths = []
    keep_urls, prob_urls = [], []
    for idx, url in enumerate(urls):
        status, file_path = download_url(url, save_dir)
        logger.info('Download={}, url={}'.format(status, file_path))
        if not status:
            keep_urls.append(url)
            file_paths.append(file_path)
        else:
            prob_urls.append(url)
    logger.info('{}, {}'.format(len(keep_urls), len(prob_urls)))
    return file_paths, keep_urls, prob_urls 


def analyze_score_distribute(predict_dict, is_norm=False):
    """统计分数分布"""
    from collections import defaultdict
    import math


    if is_norm:
        raw_scores = [v['score'] for k, v in predict_dict.items()]
        min_s, max_s = min(raw_scores), max(raw_scores)
        for k, v in predict_dict.items():
            predict_dict[k]['score'] = (v['score'] - min_s) / (max_s - min_s)

    bin_size = 0.1
    bin_cnt = defaultdict(int)

    for v in predict_dict.values():
        score = v['score']
        # 计算 bin 左边界，如 0.23 -> 0.2
        bin_left = math.floor(score / bin_size) * bin_size
        bin_right = bin_left + bin_size

        bin_key = f"[{bin_left:.1f}, {bin_right:.1f})"
        bin_cnt[bin_key] += 1

    # 按区间顺序输出
    for k in sorted(bin_cnt.keys()):
        print(f"{k:<12}\t{bin_cnt[k]}")


def write_to_excel(output_path, names, datas):
    """
    :param output_path:输出excel的路径
    :param names: excel表头标题列表
    :param datas: 数据列表，每个一行
    :return:
    """
    import xlsxwriter
    workbook = xlsxwriter.Workbook(output_path)  # 建立文件
    worksheet = workbook.add_worksheet()
    for col, name in enumerate(names):
        worksheet.write(0,col,name)
    for row, data in enumerate(datas):
        row += 1
        for col in range(len(data)):
            worksheet.write(row, col, data[col])
    workbook.close()


def analyze_distribute_and_proportion_by_TopRate(predict_dict, bin_pct=0.1):
    """按Top百分比分箱，统计单箱转化率、累计转化率及累积Lift
       predict_dict: {
            'mobile': {
                'score': xx,
                'label': xx,   # 1=正样本, 0=负样本
            }
       }
       bin_pct: 分箱百分比, 默认10%
    """
    # 按score降序排列
    sorted_items = sorted(predict_dict.items(), key=lambda x: x[1]['score'], reverse=True)
    total_num = len(sorted_items)
    total_positive = sum(1 for _, v in sorted_items if v['label'] == 1)
    overall_rate = total_positive / total_num if total_num > 0 else 0.0

    bin_num = int(round(1 / bin_pct))
    result = []

    cum_total = 0
    cum_positive = 0

    for i in range(bin_num):
        start = int(round(i * bin_pct * total_num))
        end = int(round((i + 1) * bin_pct * total_num))
        if i == bin_num - 1:
            end = total_num
        bucket_items = sorted_items[start:end]

        total_cnt = len(bucket_items)
        positive_cnt = sum(1 for _, v in bucket_items if v['label'] == 1)
        conversion_rate = positive_cnt / total_cnt if total_cnt > 0 else 0.0

        cum_total += total_cnt
        cum_positive += positive_cnt
        cum_conversion_rate = cum_positive / cum_total if cum_total > 0 else 0.0
        cum_lift = cum_conversion_rate / overall_rate if overall_rate > 0 else 0.0

        # 当前分箱的阈值：箱内最低分（即该箱右边界的score）
        bin_threshold = bucket_items[-1][1]['score'] if bucket_items else 0.0

        pct_start = round(i * bin_pct * 100)
        pct_end = round((i + 1) * bin_pct * 100)
        bin_name = f"Top{pct_start}%-{pct_end}%"

        result.append({
            "bin_name": bin_name,
            "total_cnt": total_cnt,
            "positive_cnt": positive_cnt,
            "conversion_rate": round(conversion_rate, 4),
            "cum_total_cnt": cum_total,
            "cum_positive_cnt": cum_positive,
            "cum_conversion_rate": round(cum_conversion_rate, 4),
            "cum_lift": round(cum_lift, 4),
            "threshold": round(bin_threshold, 4),
        })

    # 打印表头
    print("{:<16}{:<10}{:<10}{:<10}{:<12}{:<12}{:<12}{:<10}{:<10}".format(
        "Bin", "Positive", "Total", "Rate",
        "CumPos", "CumTotal", "CumRate", "CumLift", "Threshold"
    ))
    for r in result:
        print("{:<16}{:<10}{:<10}{:<10}{:<12}{:<12}{:<12}{:<10}{:<10}".format(
            r["bin_name"],
            r["positive_cnt"],
            r["total_cnt"],
            f"{r['conversion_rate']:.4f}",
            r["cum_positive_cnt"],
            r["cum_total_cnt"],
            f"{r['cum_conversion_rate']:.4f}",
            f"{r['cum_lift']:.4f}",
            f"{r['threshold']:.4f}"
        ))

    print(f"\nOverall: total={total_num}, positive={total_positive}, rate={overall_rate:.4f}")
    return result


def analyze_distribute_and_proportion_by_TopOrScore(predict_dict, mode='score', bucket_size=10000, is_norm=False):
    """统计分数分布及区间占比
       {
            'mobile':{
                'score': xx,
                'label': xx,
            }
       }
    """
    if mode == 'score':

        if is_norm:
            raw_scores = [d['score'] for d in pred_data.values()]
            min_s, max_s = min(raw_scores), max(raw_scores)
            pred_data = {
                d['mobile']: (d['score'] - min_s) / (max_s - min_s)
                for d in pred_data.values()
            }

        bins = defaultdict(lambda: {
            "total": 0,
            "positive": 0
        })

        bin_size = 0.1
        bin_num = int(round(1 / bin_size))
        precision = len(str(bin_size).split('.')[-1])  # 自动控制小数位

        for uid, item in predict_dict.items():
            label = item['label']
            score = item['score']

            # score = 1.0 特判
            if score >= 1.0:
                bin_idx = bin_num - 1
            else:
                bin_idx = int(score / bin_size)

            bin_left = round(bin_idx * bin_size, precision)
            bin_right = round(bin_left + bin_size, precision)
            bin_name = f"[{bin_left},{bin_right})"

            bins[bin_name]["total"] += 1
            if label == 1:
                bins[bin_name]["positive"] += 1
        
        result = []

        # 累积变量
        cum_total = 0
        cum_positive = 0

        # ⚠️ 注意：如果你想看「高分优先」，这里改成 reverse=True
        for bin_name in sorted(bins.keys(), key=lambda x: float(x.split(',')[0][1:]), reverse=True):
            total = bins[bin_name]["total"]
            positive = bins[bin_name]["positive"]
            ratio = positive / total if total > 0 else 0.0

            # 累积
            cum_total += total
            cum_positive += positive
            cum_ratio = cum_positive / cum_total if cum_total > 0 else 0.0

            result.append({
                "score_bin": bin_name,

                # 单区间
                "total_cnt": total,
                "positive_cnt": positive,
                "conversion_rate": round(ratio, 4),

                # 累积
                "cum_total_cnt": cum_total,
                "cum_positive_cnt": cum_positive,
                "cum_conversion_rate": round(cum_ratio, 4)
            })
        
        print("{:<12}{:<18}{:<18}{:<14}{:<18}{:<18}{:<14}".format(
            "ScoreBin",
            "PosCnt",
            "TotalCnt",
            "Rate",
            "CumPosCnt",
            "CumTotalCnt",
            "CumRate"
        ))

        for res in result:
            print("{:<12}{:<18}{:<18}{:<14}{:<18}{:<18}{:<14}".format(
                res["score_bin"],
                res["positive_cnt"],
                res["total_cnt"],
                f"{res['conversion_rate']:.4f}",
                res["cum_positive_cnt"],
                res["cum_total_cnt"],
                f"{res['cum_conversion_rate']:.4f}"
            ))

    elif mode == 'topk':
        items = list(predict_dict.items())
        total_num = len(items)
        bucket_num = math.ceil(total_num / bucket_size)

        result = []

        # 累积变量
        cum_total_cnt = 0
        cum_positive_cnt = 0

        for i in range(bucket_num):
            start = i * bucket_size
            end = min((i + 1) * bucket_size, total_num)
            bucket_items = items[start:end]

            # 当前区间
            total_cnt = sum(1 for _, v in bucket_items)
            positive_cnt = sum(1 for _, v in bucket_items if v['label'] == 1)
            conversion_rate = positive_cnt / total_cnt if total_cnt > 0 else 0.0

            # 累积
            cum_total_cnt += total_cnt
            cum_positive_cnt += positive_cnt
            cum_conversion_rate = (
                cum_positive_cnt / cum_total_cnt if cum_total_cnt > 0 else 0.0
            )

            result.append({
                "bucket_id": i + 1,
                "range": f"{start}-{end-1}",

                # 单区间
                "total_cnt": total_cnt,
                "positive_cnt": positive_cnt,
                "conversion_rate": round(conversion_rate, 4),

                # 累积
                "cum_total_cnt": cum_total_cnt,
                "cum_positive_cnt": cum_positive_cnt,
                "cum_conversion_rate": round(cum_conversion_rate, 4),
            })
        
        print("{:<6}{:<18}{:<10}{:<10}{:<10}{:<12}{:<12}{:<10}".format(
            "ID", "IndexRange",
            "Total", "Positive", "Rate",
            "CumTotal", "CumPositive", "CumRate"
        ))

        for r in result:
            print("{:<6}{:<18}{:<10}{:<10}{:<10}{:<12}{:<12}{:<10}".format(
                r["bucket_id"],
                r["range"],
                r["total_cnt"],
                r["positive_cnt"],
                f"{r['conversion_rate']:.4f}",
                r["cum_total_cnt"],
                r["cum_positive_cnt"],
                f"{r['cum_conversion_rate']:.4f}"
            ))



def analyze_mobile_from_dataid(mobiles, mobile2dataId):

    data_id_dict = {}
    for mobile in mobiles:
        data_id = mobile2dataId[mobile]
        if data_id not in data_id_dict:
            data_id_dict[data_id] = []
        data_id_dict[data_id].append(mobile)

    for data_id, mobiles in data_id_dict.items():
        print(f"data_id:{data_id}, mobiles:{len(mobiles)}")



def convert_to_md5(s: str):
    """手机号转md5"""
    if s is None:
        return None

    if isinstance(s, float):
        s = str(int(s))

    try:
        if not bool(re.fullmatch(r"[a-fA-F0-9]{32}", s)):
            return hashlib.md5(str(s).encode("utf-8")).hexdigest()
    except Exception as e:
        print(s)
        return None
    return s


def read_from_excel(excel_path, sheet_name, names=None, cols=-1, rows=-1):
    """
        读取excel表格中的数据，返回json数据格式,返回文件在同一路径下
        excel_path:excel表格数据
        sheet_name：对应的sheet表名称
        names：输出json的key
        rows/cols：可指定行/列范围list,不指定为全部。其中-1表示最后一行，范围list[1, -1]左闭右开，下标从0开始
        
        pip install xlrd==1.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
    """
    import os, json
    from xlrd import open_workbook,cellname
    book = open_workbook(excel_path)
    sheet = book.sheet_by_name(sheet_name)
    output_dirname = os.path.dirname(excel_path)

    col_s, col_e = 0, sheet.ncols
    row_s, row_e = 0, sheet.nrows
    if isinstance(cols, list):
        col_s, col_e = cols
        col_e = col_e if col_e != -1 else sheet.ncols
    if isinstance(rows, list):
        row_s, row_e = rows
        row_e = row_e if row_e != -1 else sheet.nrows


    if names is None:
        names = [sheet.cell_value(0, col_index) for col_index in range(col_s, col_e)]
        row_s = 1

    cnt = 0
    result_json = {}
    for row_index in range(row_s, row_e):
        results = []
        for col_index in range(col_s, col_e):
            value = sheet.cell_value(row_index, col_index)
            results.append(value)
        result_json[f'{sheet_name}_{cnt}'] = {name:result for name, result in zip(names, results)}
        cnt += 1
    return result_json
    json.dump(result_json, open(f'{output_dirname}/{sheet_name}.json','w'), ensure_ascii=False, indent=2)





def load_zhiyun_dailyOutputData():
    """加载zhiyun日常产出的外呼数据"""

    result_dir = '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls_reconstruct/results/outputs'

    map_date_dict = {
        '2-3': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0129v5Num2000w+0131v2Num2000w+0131v3Num2000w+0131v5Num2000wSubv1+0131v5Num2000wSubv2+0131v6Num2000wSubv1+0131v6Num2000wSubv2+0131v7Num2000w_d1+d2Wx_PayV20260106_w0.5_w2.0_num23298.json',]
            },
            {
                "model_name":"v20251206+p20260202+0.75",
                "files":[f'{result_dir}/zhiyun-0129v5Num2000w+0131v2Num2000w+0131v3Num2000w+0131v5Num2000wSubv1+0131v5Num2000wSubv2+0131v6Num2000wSubv1+0131v6Num2000wSubv2+0131v7Num2000w_d1+d2Wx_PayV20260202_w0.5_w2.0_num5799.json',]
            },
        ],
        '2-2': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0129v1Num2000w+0129v2Num2000w+0129v3Num2000w+0129v4Num2000wSubv1+0129v4Num2000wSubv2+0131v1Num2000w+0131v4Num2000wSubv1+0131v4Num2000wSubv2_d1+d2Wx_PayV20260106_w0.5_w2.0_num44682.json',]
            }
        ],
        '1-30': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0128v2Num2000w+0128v4Num2000wSubv1+0128v4Num2000wSubv2+0128v5Num2000w+0128v6Num2000w+0128v7Num2000wSubv1+0128v7Num2000wSubv2_d1+d2Wx_PayV20260106_w0.5_w2.0_num29593.json',]
            },
            {
                "model_name":"v20251206+p20260106+sort",
                "files":[f'{result_dir}/zhiyun-0128v2Num2000w+0128v4Num2000wSubv1+0128v4Num2000wSubv2+0128v5Num2000w+0128v6Num2000w+0128v7Num2000wSubv1+0128v7Num2000wSubv2_video_d1+d2_nostatic_addAppList_745_PayV20260106w0.5_w2.0_num19617.json',]
            },
        ],
        '1-29': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0126v3Num1000w+0127v1Num2000wSubv1+0127v1Num2000wSubv2+0127v2Num2000w+0127v3Num1000w+0128v1Num2000w+0128v3Num2000wSubv1+0128v3Num2000wSubv2_d1+d2Wx_PayV20260106_w0.5_w2.0_num16416.json',]
            },
             {
                "model_name":"v20251206+p20260127+0.75",
                "files":[f'{result_dir}/zhiyun-0126v3Num1000w+0127v1Num2000wSubv1+0127v1Num2000wSubv2+0127v2Num2000w+0127v3Num1000w+0128v1Num2000w+0128v3Num2000wSubv1+0128v3Num2000wSubv2_d1+d2Wx_PayV20260127_w0.5_w2.0_num10978.json',]
            }
        ],
        '1-28': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0120v3Num2000w+0120v4Num2000wSubv2+0120v5Num2000wSubv1+0120v5Num2000wSubv2+0126v1Num2000w+0126v2Num2000w+0121v3Num2000wSubv1_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num11126.json',]
            },
             {
                "model_name":"v20251206+p20260127+0.75",
                "files":[f'{result_dir}/zhiyun-0120v3Num2000w+0120v4Num2000wSubv2+0120v5Num2000wSubv1+0120v5Num2000wSubv2+0126v1Num2000w+0126v2Num2000w+0121v3Num2000wSubv1_video_d1+d2_nostatic_addAppList_745_video_PayV20260127_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num15508.json',]
            }
        ],
        '1-26': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0120v1Num2000w+0120v2Num2000w+0120v4Num2000wSubv1_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num19395.json',]
            }
        ],
        '1-23': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0119v3Num2000w+0119v4Num2000wSubv2+0119v5Num2000wSubv1+0119v5Num2000wSubv2_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num14201.json',]
            }
        ],
        '1-22': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0119v1Num2000w+0119v2Num2000w+0119v4Num2000wSubv1_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num12523.json',]
            }
        ],
        '1-21': [
            {
                "model_name":"v20251206+p20260106+0.75",
                "files":[f'{result_dir}/zhiyun-0118v1Num2000w+0118v3Num2000w+0118v4Num2000w+0118v5Num2000w+0118v2Num2000wSubv1+0118v2Num2000wSubv2_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num25207.json',]
            }
        ],
        '1-20': [
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyun-0117v1Num2000w+zhiyun-0117v2Num2000w+zhiyun-0117v3Num2000w+zhiyun-0117v4Num2000w+zhiyun-0117v5Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num29912.json',]
            },
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[f'{result_dir}/zhiyun-0117v1Num2000w+zhiyun-0117v2Num2000w+zhiyun-0117v3Num2000w+zhiyun-0117v4Num2000w+zhiyun-0117v5Num2000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num43990.json',]
            }
        ],
        '1-19': [
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyun-0115v1Num2000w+zhiyun-0115v2Num2000w+zhiyun-0115v3Num2000w+zhiyun-0115v4Num2000w+zhiyun-0115v5Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num49433.json',]
            },
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[f'{result_dir}/zhiyun-0115v1Num2000w+zhiyun-0115v2Num2000w+zhiyun-0115v3Num2000w+zhiyun-0115v4Num2000w+zhiyun-0115v5Num2000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num29051.json',]
            }
        ],
        '1-16': [
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyun-0114v1Num3000w+zhiyun-0114v2Num3000wSubv1+zhiyun-0114v2Num3000wSubv2+zhiyun-0114v3Num2000w+zhiyun-0114v4Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num49329.json',]
            },
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[f'{result_dir}/zhiyun-0114v1Num3000w+zhiyun-0114v2Num3000wSubv1+zhiyun-0114v2Num3000wSubv2+zhiyun-0114v3Num2000w+zhiyun-0114v4Num2000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num29223.json',]
            }
        ],
        '1-15': [
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[
                    f'{result_dir}/zhiyun-0113v1Num3000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num5959.json',
                    f'{result_dir}/zhiyun-0113v2Num3000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num19164.json'
                ]
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyun-0113v1Num3000w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            }
        ],
        '1-14': [
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[
                    f'{result_dir}/zhiyun-0112v1Num3000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num20596.json',
                    f'{result_dir}/zhiyun-0112v3Num1000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num7143.json'  
                ]
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyun-0112v2Num2000w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            },
        ],
        '1-13': [
            {
                "model_name":"v20251206",
                "files":[
                    f'{result_dir}/zhiyun-0110v2Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num40949.json'
                ]
            },
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[f'{result_dir}/zhiyun-0110v1Num3000w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num32359.json']
            }
          
        ],
        '1-12':[
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyun-0107v1Num2500w_video_d1+d2_nostatic_addAppList_745_w2.0_num70768.json',]
            },
            {
                "model_name":"v20251206+p20260106+0.5",
                "files":[f'{result_dir}/zhiyun-0107v2Num2500w_video_d1+d2_nostatic_addAppList_745_video_PayV20260106_zhiyunPay_nostatic_scalePos_addAppList_745w0.5_w2.0_num21926.json']
            }
        ],
        '1-9':[
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyunIntersect-0106v1Num2000w+zhiyunIntersect-0106v3Num1000w_video_d1+d2_nostatic_addAppList_745_w2.0_num75316.json',]
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyunIntersect-0106v2Num2000w_20260107_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            }
        ],
        '1-7':[
            {
                "model_name":"v20251206",
                "files":[
                    f'{result_dir}/zhiyunIntersect-0105v2Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num56516.json',
                    f'{result_dir}/zhiyunIntersect-0105v1Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num18426.json'
                ],
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyunIntersect-0105v1Num2000w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            }
        ],
        '1-6':[
            {
                "model_name":"v20251206",
                "files":[
                    f'{result_dir}/zhiyunIntersect-1230v1Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num57281.json',
                    f'{result_dir}/zhiyunIntersect-0104v2Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num18371.json',
                ],
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyunIntersect-0104v2Num2000w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            }
        ],
        '1-5':[
            {
                "model_name":"v20251206",
                "files":[f'{result_dir}/zhiyunIntersect-1229v2Num2000w_video_d1+d2_nostatic_addAppList_745_w2.0_num41110.json',],
            },
            {
                "model_name":"v20251224",
                "files":[f'{result_dir}/zhiyunIntersect-1229v1Num2000w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json']
            }
        ],
        # '12-26': [
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1223v22Num1250w_video_d1+d2_nostatic_addAppList_745_w2.0_num36503.json',
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1223v12Num1250w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json',
        # ],
        # '12-25':[
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1223v2Num1250w_video_d1+d2_nostatic_addAppList_745_w2.0_num36440.json',
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1223v1Num1250w_video_d1+d2+zhiyunWx_nostatic_scalePos_balance0.2_addAppList_745_num50000.json',
        # ],
        # '12-24':[
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1222v1Num1000w_video_d1+d2+zhiyunWx_nostatic_balance0.2_addAppList_745_num30854.json',
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1222v2Num1000w+zhiyuIntersect-1222v3Num500w_d1+d2+nostatic_addAppList_w2.0_num42348.json',
        # ],
        # '12-23':[
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1220v1Num1000w+zhiyuIntersect-1220v2Num500w_d1+d2+nostatic_addAppList_w2.0_num39493.json',
        #     '/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls/results/outputs/zhiyuIntersect-1220v3Num500w+zhiyuIntersect-1220v4Num500w_video_d1+d2+zhiyunWx_nostatic_balance0.2_addAppList_745_num40000.json',
        # ]
    }
    return map_date_dict






if __name__ == "__main__":
    pass

                    