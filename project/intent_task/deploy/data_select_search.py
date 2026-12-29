import os
import re
import sys
import glob
import argparse
import glob as _glob
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pandas as pd
from datetime import datetime, timedelta
from phone import Phone
# from utils import filter_called_users, filter_today_users, rerank_low_freq_users



def attach_city_profile(df, meg_dir, multi_city=False):
    """拼接 meg 画像并构建 city 列（统一为城市列表）。
    multi_city=False: 使用单列常驻城市 city，包成单元素列表
    multi_city=True : company_city 与 home_city 取并集，city 为城市列表
    """
    meg_ds = ds.dataset(meg_dir, format="parquet")
    if multi_city:
        meg_table = meg_ds.to_table(columns=['mobile_md5', 'agepoint', 'company_city', 'home_city', 'gender'])
        meg_df = meg_table.to_pandas().drop_duplicates('mobile_md5')
        df = df.merge(meg_df[['mobile_md5', 'company_city', 'home_city', 'gender', 'agepoint']], on='mobile_md5', how='inner')
        city_cols = ['company_city', 'home_city']
    else:
        meg_table = meg_ds.to_table(columns=['mobile_md5', 'agepoint', 'city', 'gender'])
        meg_df = meg_table.to_pandas().drop_duplicates('mobile_md5')
        df = df.merge(meg_df[['mobile_md5', 'city', 'gender', 'agepoint']], on='mobile_md5', how='inner')
        city_cols = ['city']

    def _union_cities(row):
        cities = set()
        for col in city_cols:
            c = row[col]
            if pd.notna(c) and str(c).strip():
                cities.add(str(c).strip())
        return sorted(cities)
    df['city'] = df.apply(_union_cities, axis=1)
    return df


def save_results(df, output_dir, select_num, prefix, gender_split=True):
    """保存结果文件"""
    today = datetime.now().strftime('%Y%m%d')
    if gender_split:
        male_num = select_num // 3 * 2
        female_num = select_num // 3
        male_df = df[df['gender'] == '男'].head(male_num)
        female_df = df[df['gender'] == '女'].head(female_num)

        print(f"\n男性Top10搜索次数:\n{male_df['query_count'].head(10).to_string()}")
        print(f"\n女性Top10搜索次数:\n{female_df['query_count'].head(10).to_string()}")

        male_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_male_md5_search_{today}.txt", index=False, header=False)
        female_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_female_md5_search_{today}.txt", index=False, header=False)
        pd.concat([male_df, female_df]).to_csv(output_dir + f"/{prefix}_search_result_{today}.csv", index=False)
        print(f"已保存: male_md5_search.txt ({male_df.shape[0]}), female_md5_search.txt ({female_df.shape[0]}), search_result.csv")
    else:
        output_df = df.head(select_num)
        print(f"\nTop10搜索次数:\n{output_df['query_count'].head(10).to_string()}")

        output_df['mobile_md5'].to_csv(output_dir + f"/{prefix}_md5_search_{today}.txt", index=False, header=False)
        output_df.to_csv(output_dir + f"/{prefix}_search_result_{today}.csv", index=False)
        print(f"已保存: md5_search.txt ({output_df.shape[0]}), search_result.csv")


def dump_excluded_queries(excluded_queries, keywords_path):
    """收集排除query（大类内未命中关键词 + 不在大类），去重按频次降序写入 excluded 文件，
    便于人工补充关键词。首次生成当天文件时写入后退出程序，已存在则追加新词。

    Args:
        excluded_queries: 待收集的 query（pandas.Series）
        keywords_path: 关键词文件路径，用于定位 intent_output 目录
    """
    excluded_dir = os.path.join(os.path.dirname(keywords_path), "../intent_output")
    os.makedirs(excluded_dir, exist_ok=True)
    excluded_path = os.path.join(excluded_dir, f"excluded_queries_{datetime.now().strftime('%Y%m%d')}.txt")

    # 读取当前目录下所有已有txt文件中的query，避免重复写入
    existing_queries = set()
    for txt_file in _glob.glob(os.path.join(excluded_dir, '*.txt')):
        with open(txt_file, 'r') as rf:
            for line in rf:
                q = line.strip()
                if q:
                    existing_queries.add(q)

    excluded_counts = excluded_queries.dropna().value_counts()
    new_queries = [q for q in excluded_counts.index if q not in existing_queries]

    # 如果当天excluded_path不存在，写入后退出程序
    if not os.path.exists(excluded_path):
        with open(excluded_path, 'w') as ef:
            for q in new_queries:
                ef.write(f"{q}\n")
        print(f"[潜在词] 总query数: {len(excluded_counts)} | 已有: {len(existing_queries)} | 新增写入: {len(new_queries)} | excluded文件已生成，程序退出")
        sys.exit(0)
    else:
        with open(excluded_path, 'a+') as ef:
            for q in new_queries:
                ef.write(f"{q}\n")
        print(f"[潜在词] 总query数: {len(excluded_counts)} | 已有: {len(existing_queries)} | 新增写入: {len(new_queries)}")


def process_search_data(data_dir, meg_dir, keywords_path, city_path, called_root, output_dirs, search_day, cycle_day, recent_day=3, min_age=27, max_age=60, beijing_split=False, rerank_lowfreq=False, rerank_score_day=30, rerank_freq_threshold=1, multi_city=False):
    """加载flat格式：搜索明细 + 单独meg画像"""

    print(f"{'='*60}")
    print(f"[配置] 年龄: {min_age}-{max_age}")
    print(f"[配置] 数据: 大搜-{'/'.join(data_dir.split('/')[-3:])}, meg-{'/'.join(meg_dir.split('/')[-3:])}")
    print(f"[配置] 关键词: {os.path.basename(keywords_path)}")
    print(f"[配置] 城市: {os.path.basename(city_path)}")
    print(f"[配置] 城市模式: {'常驻地并集(company+home)' if multi_city else '单城市'}")
    print(f"[配置] 已呼目录: {os.path.basename(called_root)}/（xlsx）")
    print(f"{'='*60}")

    cutoff = (datetime.now() - timedelta(days=search_day)).strftime('%Y%m%d')
    parquet_files = _glob.glob(os.path.join(data_dir, '**/*.parquet'), recursive=True)
    dataset = ds.dataset(parquet_files, format="parquet")
    table = dataset.to_table(
        columns=['event_day', 'query', 'query_level_1', 'query_level_2', 'query_level_3',
                    'mobile_md5'],
        filter=pc.field('event_day') >= cutoff
    )
    unique_dates = sorted(set(pc.unique(table.column('event_day')).to_pylist()))
    print(f"[1] 时间>={cutoff}过滤，日期列表: {unique_dates} | 数据量: {table.num_rows} | 用户数: {pc.count_distinct(table.column('mobile_md5')).as_py()}")

    # query_level过滤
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
    filter_table = table.filter(mask)
    print(f"[2] 筛选query大类 | 数据量: {filter_table.num_rows} | 用户数: {pc.count_distinct(filter_table.column('mobile_md5')).as_py()}")

    df = filter_table.to_pandas()

    # 关键词匹配
    if os.path.exists(keywords_path):
        with open(keywords_path, 'r') as f:
            keywords = [line.strip() for line in f if line.strip()]
        pattern = '|'.join(re.escape(k) for k in keywords)
        matched_mask = df['query'].str.contains(pattern, na=False)

        # 排除query收集（大类内未命中 + 不在关键词）外置到 dump_excluded_queries
        not_cat_queries = table.filter(pc.invert(mask)).column('query').to_pandas()
        excluded_queries = pd.concat([df.loc[~matched_mask, 'query'], not_cat_queries])
        dump_excluded_queries(excluded_queries, keywords_path)

        # [3] 强相关关键词匹配
        df = df[matched_mask]
        print(f"[3] 强相关关键词匹配 | 关键词数: {len(keywords)} | 数据量: {df.shape[0]} | 用户数: {df['mobile_md5'].nunique()}")

    # 按用户聚合（event_day 保存所有时间，与 query 一一对应）
    df = df.groupby('mobile_md5').agg({
        'query': list, 'query_level_1': 'first', 'query_level_2': 'first',
        'query_level_3': 'first', 'event_day': list
    }).reset_index()

    # meg数据拼接画像（multi_city 开关：单城市 or company/home 常驻地并集）
    df = attach_city_profile(df, meg_dir, multi_city=multi_city)
    city_nonempty = df['city'].apply(lambda x: len(x) > 0).sum()
    print(f"[4] 过滤客户底包 | 城市字段非空用户数: {city_nonempty} | 用户数: {df.shape[0]}")


    # 年龄过滤
    df = df[(df['agepoint'] >= min_age) & (df['agepoint'] <= max_age)]
    print(f"[5] 年龄{min_age}-{max_age}过滤 | 用户数: {df.shape[0]}")


    # 城市过滤
    with open(city_path, 'r') as f:
        target_cities = set(line.strip() for line in f if line.strip())

    df = df[df['city'].apply(lambda cs: bool(set(cs) & target_cities))]
    print(f"[6] 城市过滤 | 用户数: {df.shape[0]}")

    # 城市分包：根据参数决定是否将北京单独分出来
    if beijing_split:
        bj_mask = df['city'].apply(lambda cs: '北京' in cs)
        beijing_df = df[bj_mask].copy()
        df = df[~bj_mask].copy()
        print(f"[8] 城市分包 | 北京: {beijing_df.shape[0]} | 其他城市: {df.shape[0]}")
    else:
        beijing_df = None
        print(f"[8] 城市分包 | 未启用北京分包")

    # min_query_count = 2
    # df['query_count'] = df['query'].apply(len)
    # before_count = df.shape[0]
    # df = df[df['query_count'] >= min_query_count].copy()
    # print(f"[9] 搜索频次>={min_query_count}过滤 | 用户数: {before_count} -> {df.shape[0]}")
  
    print(f"\n[性别分布] 男: {len(df[df['gender'] == '男'])} | 女: {len(df[df['gender'] == '女'])}")

    print(f"\n[城市分布]")
    print(df['city'].explode().value_counts().head(10).to_string())

    # 按性别分组，按query个数降序取top 2w
    df['query_count'] = df['query'].apply(len)
    df = df.sort_values('query_count', ascending=False)

    return df, beijing_df



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理大搜家装线索数据")
    parser.add_argument("--base", default="/ssd2/liwei116/CodeSpace/LLM/Smart_Label/voc_cls/h-kehuhuaxiang/models/proj_cls", help="项目根目录")
    parser.add_argument("--data-id", default="jiazhuang_data", help="raw_data下的数据目录名")
    parser.add_argument("--company", default="weikeQJ", help="客户标识，用于匹配meg、关键词、城市和输出目录")
    parser.add_argument("--select-num", type=int, default=20000, help="最终出数量")
    parser.add_argument("--gender-split", action="store_true", help="是否按男女比例拆分出数")
    parser.add_argument("--min-age", type=int, default=27, help="最小年龄")
    parser.add_argument("--max-age", type=int, default=60, help="最大年龄")
    parser.add_argument("--cycle-day", type=int, default=30, help="历史已呼重呼周期天数")
    parser.add_argument("--recent-day", type=int, default=3, help="过滤近N天已出数用户")
    parser.add_argument("--search-day", type=int, default=7, help="搜索数据近N天过滤")
    parser.add_argument("--search-dir", default=None, help="搜索parquet数据目录，默认由base/data-id拼接")
    parser.add_argument("--meg-dir", default=None, help="meg画像目录，默认由base/data-id/company拼接")
    parser.add_argument("--keywords-path", default=None, help="关键词文件路径，默认由base/company拼接")
    parser.add_argument("--city-path", default=None, help="城市文件路径，默认由base/company拼接")
    parser.add_argument("--called-dir", default=None, help="历史已呼扫描根目录（全局去重，默认output根目录）")
    parser.add_argument("--dedupe-companies", default=None, help="出数去重客户组，逗号分隔，如weikeQJ,weikeQZ（默认仅当前客户）")
    parser.add_argument("--beijing-split", action="store_true", help="是否启用北京分包（北京单独输出）")
    parser.add_argument("--multi-city", action="store_true", help="常驻地城市模式：用 company_city 与 home_city 取并集匹配城市（默认单城市 city 列）")
    parser.add_argument("--rerank-lowfreq", action="store_true", help="是否对低频用户按前N天关键词搜索行为强度分重排序")
    parser.add_argument("--rerank-score-day", type=int, default=30, help="低频重排序打分回看天数")
    parser.add_argument("--rerank-freq-threshold", type=int, default=1, help="低频重排序阈值，query_count<=该值的用户参与重排序")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--version", default="", help="版本标识，加入输出文件名做区分（如 v1）")
    args = parser.parse_args()

    version_tag = f"_{args.version}" if args.version else ""
    prefix = f"{args.company}{version_tag}"

    search_dir = args.search_dir or f"{args.base}/raw_data/{args.data_id}/search/"
    meg_dir = args.meg_dir or f"{args.base}/raw_data/{args.data_id}/{args.company}_meg"
    keywords_path = args.keywords_path or f"{args.base}/data/jiazhuang/keyword/home_keywords_{args.company}.txt"
    city_path = args.city_path or f"{args.base}/data/jiazhuang/keyword/citys_{args.company}.txt"
    called_root = args.called_dir or f"{args.base}/data/jiazhuang/output"
    if args.dedupe_companies == 'all':
        output_root = f"{args.base}/data/jiazhuang/output"
        output_dirs = [os.path.join(output_root, d) for d in os.listdir(output_root)
                       if os.path.isdir(os.path.join(output_root, d)) and not os.path.islink(os.path.join(output_root, d))]
    else:
        dedupe_companies = [c.strip() for c in (args.dedupe_companies or args.company).split(',') if c.strip()]
        output_dirs = [f"{args.base}/data/jiazhuang/output/{c}" for c in dedupe_companies]
    output_dir = args.output_dir or f"{args.base}/data/jiazhuang/output/{args.company}"

    result_df, beijing_df = process_search_data(
        search_dir,
        meg_dir,
        keywords_path,
        city_path,
        called_root,
        output_dirs,
        search_day=args.search_day,
        cycle_day=args.cycle_day,
        recent_day=args.recent_day,
        min_age=args.min_age,
        max_age=args.max_age,
        beijing_split=args.beijing_split,
        rerank_lowfreq=args.rerank_lowfreq,
        rerank_score_day=args.rerank_score_day,
        rerank_freq_threshold=args.rerank_freq_threshold,
        multi_city=args.multi_city,
    )
    # save_results(result_df, output_dir, select_num=args.select_num, prefix=prefix, gender_split=args.gender_split)