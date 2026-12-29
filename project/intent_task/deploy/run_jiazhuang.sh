#!/bin/bash
# 家装搜索线索数据处理流程
# 用法: bash run_jiazhuang.sh

set -e

BASE="/ssd3/qianxiyu/project/intent_task/deploy"

# ===================== 需要手动配置的参数 =====================
company="zhisui"                  # 客户标识，影响meg目录/关键词/城市/输出路径
dataset_id="jiazhuang_data0724"        # raw_data下保存目录名
version="a"                        # 版本标识，加入输出文件名做区分（如 v1、v2），留空则不加
meg_path="kit/doris/idm_export/84928_1784847241904_attr/"  # 客户meg底包路径
search_path="kit/full/se_extend/home-keywords"             # 大搜search底包路径

select_num=80000
min_age=22
max_age=65
cycle_day=30               # 呼通数据去重周期（全局，所有客户）
search_day=1               # 搜索数据近N天过滤
recent_day=5               # 出数数据去重周期
dedupe_companies="weikeQZ,weikeQJ,weikeQZ_hard"  # 出数去重客户组（weike系列合并去重，逗号分隔）
gender_split=false         # true: 按男女比例拆分出数
beijing_split=true         # true: 北京单独拆分
rerank_lowfreq=false        # true: 低频用户重排序
multi_city=false             # true: 优先使用常驻地，归属地做补充；false：只使用归属地
# =============================================================

export bosAK=REDACTED
export bosSK=REDACTED
export bosBucket=customer-insight-dev
export bosHost="bj.bcebos.com"

echo "=========================================="
echo "Step 1: 下载数据 (search + meg)"
echo "  dataset_id : $dataset_id"
echo "  company   : $company"
echo "  meg_path   : $meg_path"
echo "  search_path   : $search_path"
echo "=========================================="

cd "$BASE"

python download.py \
    --data_id="${dataset_id}" \
    --feat_name="search,meg:${company}_meg" \
    --search_path="${search_path}" \
    --meg_path="${meg_path}" \
    --save_dir="raw_data/${dataset_id}"

if [[ $company == "weikeQJ" ]]; then
    ln -sfn "${BASE}/raw_data/${dataset_id}/${company}_meg" \
            "${BASE}/raw_data/${dataset_id}/weikeQZ_meg"
fi

# exit 0

echo ""
echo "=========================================="
echo "Step 2: 处理搜索数据 (company=${company})"
echo "=========================================="

EXTRA_ARGS=""
[ "$gender_split" = "true" ] && EXTRA_ARGS="$EXTRA_ARGS --gender-split"
[ "$beijing_split" = "true" ] && EXTRA_ARGS="$EXTRA_ARGS --beijing-split"
[ "$rerank_lowfreq" = "true" ] && EXTRA_ARGS="$EXTRA_ARGS --rerank-lowfreq"
[ "$multi_city" = "true" ] && EXTRA_ARGS="$EXTRA_ARGS --multi-city"

python data_select_search.py \
    --base "$BASE" \
    --company "$company" \
    --data-id "$dataset_id" \
    --select-num "$select_num" \
    --min-age "$min_age" \
    --max-age "$max_age" \
    --cycle-day "$cycle_day" \
    --search-day "$search_day" \
    --recent-day "$recent_day" \
    --dedupe-companies "$dedupe_companies" \
    --version "$version" \
    $EXTRA_ARGS

echo ""
echo "Done."
