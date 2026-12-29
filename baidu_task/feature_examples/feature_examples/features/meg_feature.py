"""
Feature processor

主要功能：
- create_cate_feature: 类别特征，根据传入的映射表将值转换为ID
- create_multihot_feature: 多值独热特征，将列表转换为多列0/1
- create_multifloat_feature: 多值加权特征，将列表转换为多列权重值
"""
import json
import polars as pl
from loguru import logger


def load_json(filename):
    """
    Read json file
    """
    try:
        with open(filename, 'rb') as f:
            data = json.loads(f.read())
        return data
    except Exception as e:
        logger.error('Read JsonFile={} failed, err_msg={}'.format(filename, e))
        return None


def _infer_enum_values(df: pl.LazyFrame, attr_name: str) -> list:
    """
    从数据中推断枚举值列表

    如果 attr_name 是列表类型，会展开列表收集所有唯一值
    否则收集列中的所有唯一值

    Args:
        df: 输入数据框
        attr_name: 属性列名

    Returns:
        推断出的枚举值列表
    """
    # 获取列的数据类型
    schema = df.collect_schema()
    col_type = schema.get(attr_name)

    if col_type is None:
        raise ValueError(f"Column '{attr_name}' not found in DataFrame")

    # 判断是否为列表类型
    is_list_type = isinstance(col_type, pl.List)

    if is_list_type:
        # 列表类型：展开列表，收集所有唯一值
        all_values = (
            df.select(pl.col(attr_name).explode().drop_nulls())
            .select(pl.col(attr_name).unique())
            .collect()
            .to_series()
            .to_list()
        )
    else:
        # 单值类型：直接收集唯一值
        all_values = (
            df.select(pl.col(attr_name).drop_nulls())
            .select(pl.col(attr_name).unique())
            .collect()
            .to_series()
            .to_list()
        )

    return all_values


def create_cate_feature(
    df: pl.LazyFrame,
    value2id_map: dict,
    id_name: str = 'mobile_md5',
    attr_name: str | None = None,
    attr_w_name: str | None = None,
    thresh: float = 0.,
) -> pl.LazyFrame:
    """
    创建类别特征，将枚举值转换为ID

    Args:
        df: 输入数据框（支持lazy或eager）
        value2id_map: 值到ID的映射表，如 {"value1": 1, "value2": 2}
        id_name: ID列名
        attr_name: 属性列名
        attr_w_name: 权重列名（可选），只有当权重 > thresh 时才进行映射
        thresh: 权重阈值

    Returns:
        转换后的数据框，包含 id_name 和 attr_name（已转换为ID）
    """
    if attr_w_name:
        # 有权重列：检查权重是否大于阈值，满足条件才映射，否则为0
        return df.select([
            pl.col(id_name),
            pl.when(pl.col(attr_w_name).fill_null(0).gt(thresh))
            .then(pl.col(attr_name).replace_strict(value2id_map, default=0))
            .otherwise(0)
            .alias(attr_name)
        ])
    else:
        # 无权重列：直接进行类别映射
        return df.select([
            pl.col(id_name),
            pl.col(attr_name).replace_strict(value2id_map, default=0).alias(attr_name)
        ])


def create_multihot_feature(
    df: pl.LazyFrame,
    enum_values: list | None = None,
    id_name: str = 'mobile_md5',
    attr_name: str | None = None,
    attr_w_name: str | None = None,
    thresh: float = 0.,
) -> pl.LazyFrame:
    """
    创建多值独热编码特征

    将列表类型的特征转换为多列独热编码：
    - col_0: 如果 col 为 None 则为 1，否则为 0
    - col_vn: 如果 vn 出现在 col 列表中则为 1，否则为 0
             如果有权重列，则只有当对应权重 > thresh 时才为 1

    Args:
        df: 输入数据框（支持lazy或eager）
        enum_values: 枚举值列表，如果为None则从数据中自动推断
        id_name: ID列名
        attr_name: 属性列名（值为列表或None）
        attr_w_name: 权重列名（可选，值为列表或None），与attr_name对应
        thresh: 权重阈值，只有当权重 > thresh 时才返回 1

    Returns:
        转换后的数据框，包含 id_name 和生成的多列特征
    """
    # 如果未提供 enum_values，从数据中推断
    if enum_values is None:
        logger.info(f"Inferring enum_values for '{attr_name}' from data...")
        enum_values = _infer_enum_values(df, attr_name)
        logger.info(f"Inferred {len(enum_values)} unique values for '{attr_name}'")

    # 初始化表达式列表，包含 id 列
    expressions = [pl.col(id_name)]

    # 添加 col_0 特征：如果原列为 None/Null 则为 1，否则为 0
    col_0_name = f"{attr_name}_0"
    expressions.append(
        pl.when(pl.col(attr_name).is_null())
        .then(1)
        .otherwise(0)
        .alias(col_0_name)
    )

    # 为每个枚举值添加 col_vn 特征
    for value in enum_values:
        col_vn_name = f"{attr_name}_{value}"

        if attr_w_name:
            # 有权重列：需要检查权重是否大于阈值
            expressions.append(
                pl.when(pl.col(attr_name).is_not_null() &
                        pl.col(attr_name).list.contains(value))
                .then(
                    pl.when(
                        pl.col(attr_w_name).list.get(
                            pl.col(attr_name).list.eval(
                                pl.element().eq(value)
                            ).list.arg_max()
                        ).gt(thresh)
                    )
                    .then(1)
                    .otherwise(0)
                )
                .otherwise(0)
                .alias(col_vn_name)
            )
        else:
            # 无权重列：直接判断值是否在列表中
            expressions.append(
                pl.when(pl.col(attr_name).is_not_null() &
                        pl.col(attr_name).list.contains(value))
                .then(1)
                .otherwise(0)
                .alias(col_vn_name)
            )

    return df.select(expressions)


def create_multifloat_feature(
    df: pl.LazyFrame,
    enum_values: list | None = None,
    id_name: str = 'mobile_md5',
    attr_name: str | None = None,
    attr_w_name: str | None = None,
) -> pl.LazyFrame:
    """
    创建多值加权特征

    将列表类型的特征转换为多列，每个值对应其权重：
    - col_0: 如果 col 为 None 则为 1，否则为 0
    - col_vn: 如果 vn 出现在 col 列表中，获取对应的 col_weight[index]，否则为 0

    Args:
        df: 输入数据框（支持lazy或eager）
        enum_values: 枚举值列表，如果为None则从数据中自动推断
        id_name: ID列名
        attr_name: 属性列名（值为列表或None）
        attr_w_name: 权重列名（值为列表或None），与attr_name对应

    Returns:
        转换后的数据框，包含 id_name 和生成的多列特征
    """
    # 如果未提供 enum_values，从数据中推断
    if enum_values is None:
        logger.info(f"Inferring enum_values for '{attr_name}' from data...")
        enum_values = _infer_enum_values(df, attr_name)
        logger.info(f"Inferred {len(enum_values)} unique values for '{attr_name}'")

    # 初始化表达式列表，包含 id 列
    expressions = [pl.col(id_name)]

    # 添加 col_0 特征：如果原列为 None/Null 则为 1，否则为 0
    col_0_name = f"{attr_name}_0"
    expressions.append(
        pl.when(pl.col(attr_name).is_null())
        .then(1)
        .otherwise(0)
        .alias(col_0_name)
    )

    # 为每个枚举值添加 col_vn 特征
    for value in enum_values:
        col_vn_name = f"{attr_name}_{value}"

        if attr_w_name:
            # 有权重列：找到值在 attr_name 列表中的索引，获取对应的权重值
            expressions.append(
                pl.when(pl.col(attr_name).is_not_null() &
                        pl.col(attr_name).list.contains(value))
                .then(
                    pl.col(attr_w_name).list.get(
                        pl.col(attr_name).list.eval(
                            pl.element().eq(value)
                        ).list.arg_max()
                    )
                )
                .otherwise(0)
                .alias(col_vn_name)
            )
        else:
            # 无权重列：类似multihot，值为1或0
            expressions.append(
                pl.when(pl.col(attr_name).is_not_null() &
                        pl.col(attr_name).list.contains(value))
                .then(1)
                .otherwise(0)
                .alias(col_vn_name)
            )

    return df.select(expressions)


def test_features() -> None:
    """测试特征处理函数"""

    # 类别特征映射表
    cat_attribute_map = {
        "gender": "性别",
        "age": "年龄",
        "constellation": "星座",
        "life_stage": "人生阶段",
        "property": "资产状况",
        "trade": "所在行业",
        "educational": "教育水平",
        "job": "职业类别",
        "income": "收入水平v5",
        "consumption": "消费水平",
        "marriage": "婚姻状况",
        "social_level/阶层-区分城市线级": "经济阶层/阶层-区分城市线级",
        "social_level/阶层-不区分城市线级": "经济阶层/阶层-不区分城市线级",
        "social_level/常驻城市线级": "经济阶层/常驻城市线级"
    }

    # 多值特征映射表
    multicat_attribute_map = {
        "group": "特色人群",
        "applist/install": "应用在装",
        "applist/uninstall": "应用卸载"
    }

    multifloat_attribute_map = {
        "device/brand": "设备品牌",
        "device/operate": "设备运营商"
    }

    # 加载枚举数据
    enum_file = "test_data/enum_data.json"
    enum_data = load_json(enum_file)
    enum_map = {item['key']: item for item in enum_data}

    df = pl.scan_parquet('test_data/union_sample.parquet')
    df = process_raw_meg(df, enum_map)

    # 处理类别特征
    for col in cat_attribute_map:
        logger.info(f"Processing category feature: {col}")
        cur_enum = enum_map[col]
        # 构建值到ID的映射表（从1开始编号，0表示未知）
        value2id_map = {v: idx + 1 for idx, v in enumerate(cur_enum['value'])}
        cur_df = create_cate_feature(df, value2id_map, 'mobile_md5', col, col + '_weight', thresh=0.)
        cur_df.sink_parquet(f'output/{col.replace("/", "-")}.parquet')

    # 处理多值特征
    for col in multicat_attribute_map:
        logger.info(f"Processing multihot feature: {col}")
        cur_enum = enum_map[col]
        cur_df = create_multihot_feature(df, cur_enum['value'], 'mobile_md5', col, col + '_weight')
        cur_df.sink_parquet(f'output/{col.replace("/", "-")}.parquet')

    # 处理多值特征
    for col in multifloat_attribute_map:
        logger.info(f"Processing multihot feature: {col}")
        cur_enum = enum_map[col]
        cur_df = create_multifloat_feature(df, cur_enum['value'], 'mobile_md5', col, col + '_weight')
        cur_df.sink_parquet(f'output/{col.replace("/", "-")}.parquet')


if __name__ == "__main__":
    test_features()
