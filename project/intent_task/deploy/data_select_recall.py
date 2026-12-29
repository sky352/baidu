"""
召回脚本：从 LLM 标注的「被排除 query」结果中，捞回 装修启动/装修实施 ×
综合装修/基础装修/家居定制 的 query，再用这批 query 精确匹配当天大搜数据中
搜过它们的用户，套用与 data_select_search.py 完全一致的后续过滤链后出数。

输入: intent_output/llm_result/excluded_queries_{day}.txt （LLM 标注 JSON）
"""

import os
import re
import json
import argparse
import glob as _glob
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pandas as pd
from datetime import datetime, timedelta
from utils import filter_called_users, filter_today_users


#c模型 召回保留规则：装修阶段 × 装修方向
KEEP_STAGE = {'装修启动'}#, '装修实施'}
KEEP_DIRECTION = {'综合装修', '基础装修'}#, '家居定制'}

#c2模型
KEEP_STAGE = {'装修实施'}
KEEP_DIRECTION = {'综合装修', '基础装修', '家居定制'}

def load_recall_queries(llm_result_dir):
    """从 LLM 标注结果目录下的所有 txt 中，按 阶段×方向 规则捞回 query，返回去重后的 set"""
    txt_files = sorted(_glob.glob(os.path.join(llm_result_dir, '*.txt')))
    if not txt_files:
        raise FileNotFoundError(f"未在目录找到任何 txt 文件: {llm_result_dir}")
    queries = set()
    total = 0
    for path in txt_files:
        with open(path, 'r') as f:
            data = json.load(f)
        total += len(data)
        hit = 0
        for d in data:
            p = d.get('prediction', {})
            if p.get('decoration_stage') in KEEP_STAGE and p.get('decoration_direction') in KEEP_DIRECTION:
                q = d.get('query')
                if q is not None and str(q).strip():
                    queries.add(q)
                    hit += 1
        # print(f"[召回] {os.path.basename(path)} | 标注数: {len(data)} | 命中: {hit}")
    print(f"[召回] 文件数: {len(txt_files)} | LLM 标注总数: {total} | 命中 阶段{KEEP_STAGE}×方向{KEEP_DIRECTION} 去重 query: {len(queries)}")
    return queries


def filter_search_direct_users(df, table, keywords_path, md5_col='mobile_md5', prefix=""):
    """可插拔：从 recall 结果中去除「当天 search 直出结果」用户，衡量 recall 的增量。

    复现 data_select_search.py 截止「# 关键词匹配」步骤的出数逻辑
    （query大类过滤 + 强相关关键词匹配），得到 search 直出用户 md5 集合，
    再从 recall 的 df 中剔除已被覆盖的用户。

    Args:
        df: recall 步骤[3]之后的明细（含 md5_col）
        table: 大搜原始 pyarrow.Table（含 query/query_level_1-3/mobile_md5）
        keywords_path: search 使用的关键词文件路径
    """
    if not os.path.exists(keywords_path):
        print(f"{prefix} 关键词文件不存在，跳过 search 直出去重: {keywords_path}")
        return df

    # query大类过滤（与 data_select_search 一致）
    mask = pc.or_(
        pc.or_(
            pc.starts_with(table.column('query_level_1'), '房产装修'),
            pc.starts_with(table.column('query_level_1'), '装修建材')
        ),
        pc.or_(
            pc.starts_with(table.column('query_level_2'), '家具家居'),
            pc.starts_with(table.column('query_level_2'), '家用电器')
        )
    )
    cat_df = table.filter(mask).select(['query', md5_col]).to_pandas()

    # 强相关关键词匹配
    with open(keywords_path, 'r') as f:
        keywords = [line.strip() for line in f if line.strip()]
    pattern = '|'.join(re.escape(k) for k in keywords)
    search_direct_md5 = set(cat_df.loc[cat_df['query'].str.contains(pattern, na=False), md5_col])

    before = df[md5_col].nunique()
    df = df[~df[md5_col].isin(search_direct_md5)]
    after = df[md5_col].nunique()
    print(f"{prefix} 去除当天search直出结果 | search直出用户: {len(search_direct_md5):,} | recall用户: {before:,} -> {after:,} (增量: {after:,})")
    return df


def recall_users(data_dir, meg_dir, llm_result_dir, city_path, called_root, output_dirs,
                 search_day, cycle_day, recent_day=3, min_age=27, max_age=60, beijing_split=False,
                 keywords_path=None, dedup_search_direct=True):
    """
    召回当天被排除、但 LLM 判定为目标意图的用户。
    过滤链与 data_select_search.py 的 process_search_data 保持一致：
    query大类 -> 召回query精确匹配 -> 按用户聚合 -> meg画像 -> 年龄 -> 城市
    -> 历史已呼 -> 近N天去重 -> 北京分包 -> 按query数降序
    """
    print(f"{'='*60}")
    print(f"[配置] 召回规则: 阶段{KEEP_STAGE} × 方向{KEEP_DIRECTION}")
    print(f"[配置] 年龄: {min_age}-{max_age}")
    print(f"[配置] 数据: 大搜-{'/'.join(data_dir.split('/')[-3:])}, meg-{'/'.join(meg_dir.split('/')[-3:])}")
    print(f"[配置] LLM结果目录: {llm_result_dir}")
    print(f"[配置] 城市: {os.path.basename(city_path)}")
    print(f"[配置] 已呼目录: {os.path.basename(called_root)}/（xlsx）")
    print(f"{'='*60}")

    # 召回 query 集合
    recall_queries = load_recall_queries(llm_result_dir)
    if not recall_queries:
        raise ValueError("召回 query 为空，请检查 LLM 结果文件与规则")

    # 读大搜数据（与主脚本同样的时间过滤）
    cutoff = (datetime.now() - timedelta(days=search_day)).strftime('%Y%m%d')
    parquet_files = _glob.glob(os.path.join(data_dir, '**/*.parquet'), recursive=True)
    dataset = ds.dataset(parquet_files, format="parquet")
    table = dataset.to_table(
        columns=['event_day', 'query', 'query_level_1', 'query_level_2', 'query_level_3', 'mobile_md5'],
        filter=pc.field('event_day') >= cutoff
    )
    unique_dates = sorted(set(pc.unique(table.column('event_day')).to_pylist()))
    print(f"[1] 时间>={cutoff}过滤，日期列表: {unique_dates} | 数据量: {table.num_rows} | 用户数: {pc.count_distinct(table.column('mobile_md5')).as_py()}")

    df = table.to_pandas()

    # 召回 query 精确匹配（LLM 按完整 query 标注，故用 isin 精确命中）
    df = df[df['query'].isin(recall_queries)]
    print(f"[3] 召回query精确匹配 | 命中query种类: {df['query'].nunique()} | 数据量: {df.shape[0]} | 用户数: {df['mobile_md5'].nunique()}")

    # 可插拔：去除当天 search 直出结果用户，衡量 recall 的增量
    if dedup_search_direct:
        df = filter_search_direct_users(df, table, keywords_path, prefix="[3.5]")

    # 按用户聚合（event_day 保存所有时间，与 query 一一对应）
    df = df.groupby('mobile_md5').agg({
        'query': list, 'query_level_1': 'first', 'query_level_2': 'first',
        'query_level_3': 'first', 'event_day': list
    }).reset_index()

    # meg数据拼接画像
    meg_ds = ds.dataset(meg_dir, format="parquet")
    meg_table = meg_ds.to_table(columns=['mobile_md5', 'agepoint', 'city', 'gender'])
    meg_df = meg_table.to_pandas().drop_duplicates('mobile_md5')
    df = df.merge(meg_df[['mobile_md5', 'city', 'gender', 'agepoint']], on='mobile_md5', how='inner')
    print(f"[4] 过滤客户底包 | 用户数: {df.shape[0]}")

    # 年龄过滤
    df = df[(df['agepoint'] >= min_age) & (df['agepoint'] <= max_age)]
    print(f"[5] 年龄{min_age}-{max_age}过滤 | 用户数: {df.shape[0]}")

    # 城市过滤
    with open(city_path, 'r') as f:
        target_cities = set(line.strip() for line in f if line.strip())
    df = df[df['city'].isin(target_cities)]
    print(f"[6] 城市过滤 | 用户数: {df.shape[0]}")

    # 历史已呼用户过滤（全局）
    df = filter_called_users(called_root, df, cycle_day, "[7]")

    # 近N天出数用户过滤（客户组）
    df = filter_today_users(output_dirs, df, "[8]", days=recent_day)

    # 城市分包：根据参数决定是否将北京单独分出来
    if beijing_split:
        beijing_df = df[df['city'] == '北京'].copy()
        df = df[df['city'] != '北京'].copy()
        print(f"[8] 城市分包 | 北京: {beijing_df.shape[0]} | 其他城市: {df.shape[0]}")
    else:
        beijing_df = None
        print(f"[8] 城市分包 | 未启用北京分包")

    print(f"\n[性别分布] 男: {len(df[df['gender'] == '男'])} | 女: {len(df[df['gender'] == '女'])}")
    print(f"\n[城市分布]")
    print(df['city'].value_counts().head(10).to_string())

    # 按query个数降序
    df['query_count'] = df['query'].apply(len)
    df = df.sort_values('query_count', ascending=False)
    if beijing_df is not None:
        beijing_df['query_count'] = beijing_df['query'].apply(len)
        beijing_df = beijing_df.sort_values('query_count', ascending=False)
    return df, beijing_df


def save_results(df, output_dir, select_num, prefix, gender_split=True):
    """保存结果文件（与 data_select_search.py 一致）"""
    today = datetime.now().strftime('%Y%m%d')
    os.makedirs(output_dir, exist_ok=True)
    if gender_split:
        male_num = select_num // 3 * 2
        female_num = select_num // 3
        male_df = df[df['gender'] == '男'].head(male_num)
        female_df = df[df['gender'] == '女'].head(female_num)

        print(f"\n男性Top10搜索次数:\n{male_df['query_count'].head(10).to_string()}")
        print(f"\n女性Top10搜索次数:\n{female_df['query_count'].head(10).to_string()}")

        male_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_intent_male_md5_search_{today}.txt", index=False, header=False)
        female_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_intent_female_md5_search_{today}.txt", index=False, header=False)
        pd.concat([male_df, female_df]).to_csv(output_dir + f"/{prefix}_search_result_{today}.csv", index=False)
        print(f"已保存: {prefix}_male_md5_search_{today}.txt ({male_df.shape[0]}), {prefix}_intent_female_md5_search_{today}.txt ({female_df.shape[0]}), {prefix}_intent_search_result_{today}.csv")
    else:
        output_df = df.head(select_num)
        print(f"\nTop10搜索次数:\n{output_df['query_count'].head(10).to_string()}")

        output_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_intent_md5_search_{today}.txt", index=False, header=False)
        output_df.to_csv(output_dir + f"/{prefix}_intent_search_result_{today}.csv", index=False)
        print(f"已保存: {prefix}_intent_md5_search_{today}.txt ({output_df.shape[0]}), {prefix}_intent_search_result_{today}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="召回被排除但LLM判定为目标意图的用户")
    parser.add_argument("--base", default="/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls", help="项目根目录")
    parser.add_argument("--data-id", default="jiazhuang_data0701", help="raw_data下的数据目录名")
    parser.add_argument("--company", default="zhisui", help="客户标识，用于匹配meg、城市和输出目录")
    parser.add_argument("--select-num", type=int, default=20000, help="最终出数量")
    parser.add_argument("--gender-split", action="store_true", help="是否按男女比例拆分出数")
    parser.add_argument("--min-age", type=int, default=27, help="最小年龄")
    parser.add_argument("--max-age", type=int, default=60, help="最大年龄")
    parser.add_argument("--cycle-day", type=int, default=30, help="历史已呼重呼周期天数")
    parser.add_argument("--recent-day", type=int, default=5, help="过滤近N天已出数用户")
    parser.add_argument("--search-day", type=int, default=4, help="搜索数据近N天过滤")
    parser.add_argument("--search-dir", default=None, help="搜索parquet数据目录，默认由base/data-id拼接")
    parser.add_argument("--meg-dir", default=None, help="meg画像目录，默认由base/data-id/company拼接")
    parser.add_argument("--llm-result-dir", default=None, help="LLM标注结果目录（读取目录下所有txt），默认intent_output/llm_result")
    parser.add_argument("--city-path", default=None, help="城市文件路径，默认由base/company拼接")
    parser.add_argument("--keywords-path", default=None, help="search直出去重用的关键词文件路径，默认由base/company拼接")
    parser.add_argument("--called-dir", default=None, help="历史已呼扫描根目录（全局去重，默认output根目录）")
    parser.add_argument("--dedupe-companies", default=None, help="出数去重客户组，逗号分隔（默认仅当前客户）")
    parser.add_argument("--beijing-split", action="store_true", help="是否启用北京分包（北京单独输出）")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--version", default="", help="版本标识，加入输出文件名做区分（如 v1）")
    args = parser.parse_args()

    version_tag = f"_{args.version}" if args.version else ""
    prefix = f"{args.company}{version_tag}"

    search_dir = args.search_dir or f"{args.base}/raw_data/{args.data_id}/search/"
    meg_dir = args.meg_dir or f"{args.base}/raw_data/{args.data_id}/{args.company}_meg"
    llm_result_dir = args.llm_result_dir or f"{args.base}/data/jiazhuang/intent_output/llm_result"
    city_path = args.city_path or f"{args.base}/data/jiazhuang/keyword/citys_{args.company}.txt"
    keywords_path = args.keywords_path or f"{args.base}/data/jiazhuang/keyword/home_keywords_weikeQZ.txt"
    called_root = args.called_dir or f"{args.base}/data/jiazhuang/output"
    if args.dedupe_companies == 'all':
        output_root = f"{args.base}/data/jiazhuang/output"
        output_dirs = [os.path.join(output_root, d) for d in os.listdir(output_root)
                       if os.path.isdir(os.path.join(output_root, d)) and not os.path.islink(os.path.join(output_root, d))]
    else:
        dedupe_companies = [c.strip() for c in (args.dedupe_companies or args.company).split(',') if c.strip()]
        output_dirs = [f"{args.base}/data/jiazhuang/output/{c}" for c in dedupe_companies]
    output_dir = args.output_dir or f"{args.base}/data/jiazhuang/output/{args.company}"

    result_df, beijing_df = recall_users(
        search_dir,
        meg_dir,
        llm_result_dir,
        city_path,
        called_root,
        output_dirs,
        search_day=args.search_day,
        cycle_day=args.cycle_day,
        recent_day=args.recent_day,
        min_age=args.min_age,
        max_age=args.max_age,
        beijing_split=args.beijing_split,
        keywords_path=keywords_path,
    )
    save_results(result_df, output_dir, select_num=args.select_num, prefix=prefix, gender_split=args.gender_split)