
export bosAK=REDACTED
export bosSK=REDACTED
export bosBucket=customer-insight-dev
export bosHost="bj.bcebos.com"

dataset_id="jiazhuang"
meg_path="kit/doris/idm_export/84158_1781386771005_attr/"
search_path="kit/full/se_extend/home-keywords"
bjh_path="kit/upload/tmp/DD3D19E0115E4BCDAD42589BE056E64D/search_car_all_brands_match_20260606/"
feed_path="kit/full/feed_idm/"


IFS="-" read -ra name_arr <<< "$dataset_id"
dataset=${name_arr[0]}
data_part=${name_arr[1]}
echo "dataset=[$dataset], part=[$data_part]"

save_dir=raw_data/${dataset_id}

python download.py \
    --data_id=${dataset_id} \
    --feat_name="feed:jiazhuang_feed_data" \
    --meg_path=$meg_path \
    --search_path=$search_path \
    --feed_path=$feed_path \
    --bjh_path=$bjh_path \
    --save_dir=${save_dir}
