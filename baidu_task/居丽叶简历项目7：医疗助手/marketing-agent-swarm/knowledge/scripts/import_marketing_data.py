"""
知识库数据导入脚本
导入营销数据相关的指标定义、表结构、埋点字典等
"""
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from knowledge.milvus_kb import MarketingKnowledgeBase


def get_marketing_documents():
    """生成营销知识库文档数据"""
    documents = []

    # ===== 1. 指标定义 (metric_definition) =====
    metrics = [
        {
            "id": "metric_001",
            "content": "DAU（日活跃用户数）：统计周期内（自然日）启动过应用的去重设备数。计算公式：COUNT(DISTINCT device_id) WHERE date = 当前日期。数据来源：dwd_user_active_log。更新频率：T+1。",
            "metadata": {"type": "metric_definition", "name": "DAU", "category": "核心指标"}
        },
        {
            "id": "metric_002",
            "content": "MAU（月活跃用户数）：统计周期内（自然月）启动过应用的去重设备数。计算公式：COUNT(DISTINCT device_id) WHERE month = 当前月份。数据来源：dwd_user_active_log。更新频率：T+1。",
            "metadata": {"type": "metric_definition", "name": "MAU", "category": "核心指标"}
        },
        {
            "id": "metric_003",
            "content": "留存率（Retention Rate）：某日新增用户在后续第N天再次启动应用的比例。次日留存率 = （当日新增且次日活跃用户数 / 当日新增用户数）* 100%。7日留存、30日留存同理。数据来源：dws_user_retention。",
            "metadata": {"type": "metric_definition", "name": "留存率", "category": "留存指标"}
        },
        {
            "id": "metric_004",
            "content": "转化率（Conversion Rate）：完成目标行为的用户数 / 进入流程的用户数 * 100%。如注册转化率 = 注册成功用户数 / 下载App用户数。支付转化率 = 支付成功用户数 / 进入结算页用户数。",
            "metadata": {"type": "metric_definition", "name": "转化率", "category": "转化指标"}
        },
        {
            "id": "metric_005",
            "content": "ARPU（每用户平均收入）：总营收 / 活跃用户数。ARPPU（每付费用户平均收入）：总营收 / 付费用户数。LTV（用户生命周期价值）：单个用户在整个生命周期内的总贡献收入，通常用 cohorts 方法估算。",
            "metadata": {"type": "metric_definition", "name": "ARPU/ARPPU/LTV", "category": "营收指标"}
        },
        {
            "id": "metric_006",
            "content": "ROI（投资回报率）：(营收 - 成本) / 成本 * 100%。营销活动ROI = 活动带来的增量营收 / 活动投入成本。ROAS（广告支出回报比）：广告带来的直接收入 / 广告花费。",
            "metadata": {"type": "metric_definition", "name": "ROI/ROAS", "category": "效果指标"}
        },
        {
            "id": "metric_007",
            "content": "CTR（点击率）：广告/内容被点击次数 / 展示次数 * 100%。CVR（点击转化率）：转化次数 / 点击次数 * 100%。CPM（千次展示成本）：广告花费 / 展示次数 * 1000。CPC（单次点击成本）：广告花费 / 点击次数。",
            "metadata": {"type": "metric_definition", "name": "CTR/CVR/CPM/CPC", "category": "广告指标"}
        },
        {
            "id": "metric_008",
            "content": "NPS（净推荐值）：推荐者比例(9-10分) - 贬损者比例(0-6分)。用于衡量用户忠诚度和口碑。计算方式：问卷调查打分后按公式聚合。",
            "metadata": {"type": "metric_definition", "name": "NPS", "category": "体验指标"}
        },
        {
            "id": "metric_009",
            "content": "GMV（商品交易总额）：一定时间范围内所有订单的金额总和。注意GMV不等于实际收入（含取消订单、退款等）。实际收入 = GMV - 退款 - 取消 - 优惠补贴。",
            "metadata": {"type": "metric_definition", "name": "GMV", "category": "交易指标"}
        },
        {
            "id": "metric_010",
            "content": "用户生命周期阶段定义：新用户（注册≤7天）、成长用户（8-30天）、成熟用户（31-90天）、沉睡用户（91-180天无活跃）、流失用户（>180天无活跃）。各阶段对应不同的运营策略和触达方式。",
            "metadata": {"type": "metric_definition", "name": "用户生命周期", "category": "用户分群"}
        },
    ]
    documents.extend(metrics)

    # ===== 2. 表结构 (table_schema) =====
    tables = [
        {
            "id": "table_001",
            "content": "dwd_user_active_log（用户活跃日志明细表）：记录每个设备的每日活跃行为。关键字段：device_id（设备ID，VARCHAR）、user_id（用户ID，BIGINT）、app_version（版本号）、channel（渠道来源）、platform（iOS/Android）、active_time（首次活跃时间）、last_active_time（最后活跃时间）、date（分区日期）。分区字段：dt。更新频率：T+1。",
            "metadata": {"type": "table_schema", "name": "dwd_user_active_log", "layer": "DWD"}
        },
        {
            "id": "table_002",
            "content": "dwd_order_detail（订单明细表）：记录每笔订单的详细信息。关键字段：order_id（订单号）、user_id（用户ID）、order_amount（订单金额）、pay_amount（实付金额）、order_status（订单状态）、payment_method（支付方式）、coupon_id（优惠券ID）、create_time（下单时间）、pay_time（支付时间）、dt（分区日期）。分区字段：dt。",
            "metadata": {"type": "table_schema", "name": "dwd_order_detail", "layer": "DWD"}
        },
        {
            "id": "table_003",
            "content": "dws_user_profile（用户画像宽表）：用户维度的汇总宽表。关键字段：user_id、register_date（注册日期）、register_channel（注册渠道）、city（城市）、age_group（年龄段）、gender（性别）、member_level（会员等级）、total_order_cnt（累计订单数）、total_pay_amt（累计支付金额）、last_order_date（最近下单日期）、rfm_segment（RFM分群标签）、user_lifecycle_stage（生命周期阶段）。分区字段：dt。",
            "metadata": {"type": "table_schema", "name": "dws_user_profile", "layer": "DWS"}
        },
        {
            "id": "table_004",
            "content": "dws_user_retention（用户留存表）：按注册日期分 cohort 的留存数据。关键字段：cohort_date（注册日期）、reg_cnt（当日注册人数）、d1_retention/d7_retention/d30_retention（1/7/30日留存率）。分区字段：cohort_dt。",
            "metadata": {"type": "table_schema", "name": "dws_user_retention", "layer": "DWS"}
        },
        {
            "id": "table_005",
            "content": "ads_channel_effect（渠道效果汇总表）：按渠道+日期汇总的广告投放效果。关键字段：channel_name（渠道名）、campaign_id（计划ID）、date（日期）、impressions（曝光量）、clicks（点击量）、cost（花费）、conversions（转化数）、revenue（带来营收）、ctr（点击率）、cvr（转化率）、roas（广告ROI）。分区字段：dt。",
            "metadata": {"type": "table_schema", "name": "ads_channel_effect", "layer": "ADS"}
        },
        {
            "id": "table_006",
            "content": "dim_event_dict（埋点事件字典表）：所有埋点事件的定义。关键字段：event_name（事件名）、event_id（事件ID）、event_category（事件分类：exposure/click/pageview/custom）、params_json（参数定义JSON）、description（事件说明）、owner（负责人）、create_time（创建时间）。",
            "metadata": {"type": "table_schema", "name": "dim_event_dict", "layer": "DIM"}
        },
    ]
    documents.extend(tables)

    # ===== 3. 埋点字典 (event_dict) =====
    events = [
        {
            "id": "event_001",
            "content": "event_app_start（App启动）：用户打开App时触发。参数：entry_type（启动方式：push/notification/deep_link/cold_start）、pre_page（来源页面）、session_id（会话ID）。用途：计算DAU、分析启动来源分布。",
            "metadata": {"type": "event_dict", "name": "event_app_start", "category": "lifecycle"}
        },
        {
            "id": "event_002",
            "content": "event_page_view（页面浏览）：用户进入页面时触发。参数：page_name（页面名）、page_params（页面参数JSON）、referrer（来源页面）、stay_duration（停留时长ms）。用途：漏斗分析、页面PV/UV统计。",
            "metadata": {"type": "event_dict", "name": "event_page_view", "category": "pageview"}
        },
        {
            "id": "event_003",
            "content": "event_click_banner（Banner点击）：用户点击首页Banner时触发。参数：banner_id（Banner ID）、position（位置序号）、target_url（跳转链接）、material_id（素材ID）。用途：Banner CTR 分析、素材效果对比。",
            "metadata": {"type": "event_dict", "name": "event_click_banner", "category": "click"}
        },
        {
            "id": "event_004",
            "content": "event_add_to_cart（加入购物车）：用户将商品加入购物车时触发。参数：sku_id（商品ID）、sku_name（商品名称）、price（单价）、quantity（数量）、source_page（来源页面）。用途：购物车漏斗、商品偏好分析。",
            "metadata": {"type": "event_dict", "name": "event_add_to_cart", "category": "action"}
        },
        {
            "id": "event_005",
            "content": "event_submit_order（提交订单）：用户提交订单时触发。参数：order_id（订单ID）、sku_list（商品列表JSON）、total_amount（总金额）、coupon_amount（优惠金额）、payment_method（支付方式）。用途：转化漏斗、GMV统计。",
            "metadata": {"type": "event_dict", "name": "event_submit_order", "category": "action"}
        },
        {
            "id": "event_006",
            "content": "event_payment_success（支付成功）：用户完成支付时触发。参数：order_id（订单ID）、pay_amount（实付金额）、pay_channel（支付渠道）、pay_time（支付时间戳）。用途：支付转化率、营收统计、ARPU计算。",
            "metadata": {"type": "event_dict", "name": "event_payment_success", "category": "conversion"}
        },
        {
            "id": "event_007",
            "content": "event_search（搜索行为）：用户执行搜索时触发。参数：keyword（搜索词）、search_result_count（结果数量）、click_rank（点击结果的排名）、category_filter（筛选分类）。用途：搜索分析、需求洞察。",
            "metadata": {"type": "event_dict", "name": "event_search", "category": "action"}
        },
        {
            "id": "event_008",
            "content": "event_push_received（推送接收）：用户收到Push推送时触发。参数：push_id（推送ID）、push_type（推送类型）、title（标题）、action_type（动作类型）。用途：Push触达率、Push CTR 计算。",
            "metadata": {"type": "event_dict", "name": "event_push_received", "category": "notification"}
        },
    ]
    documents.extend(events)

    # ===== 4. 标签规则 (tag_rule) =====
    tags = [
        {
            "id": "tag_001",
            "content": "高价值用户标签规则：近30天消费金额 >= 500元 且 近30天访问天数 >= 7天 且 最近一次下单距今天数 <= 15天。适用场景：VIP运营、专属客服、高价值用户召回。",
            "metadata": {"type": "tag_rule", "name": "高价值用户", "category": "价值分层"}
        },
        {
            "id": "tag_002",
            "content": "价格敏感型用户标签规则：优惠券使用率 > 60% 且 平均折扣深度 > 30% 且 偏好参与秒杀/拼团活动。适用场景：优惠券定向发放、促销活动精准触达。",
            "metadata": {"type": "tag_rule", "name": "价格敏感型", "category": "行为特征"}
        },
        {
            "id": "tag_003",
            "content": "流失预警标签规则：近7天未登录 且 近30天登录天数 < 3天 且 累计登录天数 > 10天（非新用户）。适用场景：流失预警、主动召回Push/短信触达。",
            "metadata": {"type": "tag_rule", "name": "流失预警", "category": "生命周期"}
        },
        {
            "id": "tag_004",
            "content": "RFM 分群规则：R（Recency，最近购买距今天数）分为 R1(<=7)/R2(8-30)/R3(31-90)/R4(>90)；F（Frequency，近90天购买次数）分为 F1(>=10)/F2(5-9)/F3(1-4)/F4(0)；M（Monetary，近90天消费金额）分为 M1(>=2000)/M2(500-1999)/M3(100-499)/M4(<100)。组合产生 4x4x4=64 个细分群体，通常归纳为8大核心群组。",
            "metadata": {"type": "tag_rule", "name": "RFM分群", "category": "价值分层"}
        },
    ]
    documents.extend(tags)

    # ===== 5. 分析模板 (analysis_template) =====
    templates = [
        {
            "id": "tpl_001",
            "content": "活动效果分析模板：1.活动概览（活动名称/时间/目标/预算）；2.流量表现（曝光→点击→到达→参与 各环节数据及转化率）；3.用户画像（参与用户 vs 未参与用户的对比）；4.业务结果（GMV/订单量/新客数 vs 目标值）；5.渠道贡献（各渠道 ROI 排序）；6.结论与建议（亮点/问题/下一步行动）。",
            "metadata": {"type": "analysis_template", "name": "活动效果分析", "category": "效果评估"}
        },
        {
            "id": "tpl_002",
            "content": "用户增长分析模板：1.新增趋势（日/周/月新增用户趋势图）；2.获客质量（各渠道新客留存率/付费率/LTV 对比）；3.激活漏斗（下载→注册→首单 各步骤转化率）；4.留存曲线（Cohort 留存热力图）；5.关键发现与建议。",
            "metadata": {"type": "analysis_template", "name": "用户增长分析", "category": "增长分析"}
        },
        {
            "id": "tpl_003",
            "content": "归因分析模板：1.归因窗口期设定（点击归因7天/视图归因1天）；2.归因模型选择（末次点击/线性/位置衰减/数据驱动）；3.各渠道归因贡献（触达/点击/转化/营收）；4.辅助转化路径分析（多触点路径可视化）；5.渠道策略建议。",
            "metadata": {"type": "analysis_template", "name": "归因分析", "category": "渠道分析"}
        },
    ]
    documents.extend(templates)

    # ===== 6. 历史案例 (historical_case) =====
    cases = [
        {
            "id": "case_001",
            "content": "双11大促归因分析案例（2024年）：活动期间总GMV 5000万，同比+35%。渠道贡献：自有渠道40%（小程序+App Push）、付费广告35%（信息流+搜索）、SEO 15%、其他10%。关键发现：信息流渠道 ROI 从 2.1 提升到 3.4（优化了素材定向），但 SEO 渠道转化率下降 12%（需排查落地页加载速度）。建议：加大信息流预算，优化SEO落地页体验。",
            "metadata": {"type": "historical_case", "name": "双11归因分析", "category": "大促复盘"}
        },
        {
            "id": "case_002",
            "content": "用户流失召回案例（2024Q3）：针对近30天未登录的 50万沉默用户进行短信+Push组合召回。A/B测试结果：仅Push 组唤醒率 3.2%，仅短信组 5.8%，Push+短信组合组 8.7%（p<0.01 显著）。召回用户次月留存 42%，高于新客同期留存 28%。建议：对流失预警用户采用多通道组合触达策略。",
            "metadata": {"type": "historical_case", "name": "流失召回AB测试", "category": "用户运营"}
        },
        {
            "id": "case_003",
            "content": "XGBoost 购物意向预测模型案例：目标预测用户未来7天内是否下单。特征 120 维（用户属性 20 + 行为统计 70 + 序列特征 30）。模型 AUC=0.82，KS=0.58，Top10% 用户命中率 45%。上线后营销触达效率提升 2.3 倍（相同预算下转化数 +130%）。特征重要性 Top3：近7天下单次数、近30天浏览商品数、上次下单距今天数。",
            "metadata": {"type": "historical_case", "name": "购物意向预测模型", "category": "建模案例"}
        },
    ]
    documents.extend(cases)

    return documents


def main():
    """初始化并导入知识库数据"""
    print("=" * 60)
    print("初始化营销数据分析知识库")
    print("=" * 60)

    kb = MarketingKnowledgeBase()

    # 清空旧数据（可选）
    # kb.delete_collection()

    # 获取文档数据
    documents = get_marketing_documents()
    print(f"\n准备导入 {len(documents)} 条文档...")

    # 导入
    count = kb.add_documents(documents)
    print(f"✅ 成功导入 {count} 个文本块")

    # 统计
    total = kb.count_documents()
    print(f"\n📊 知识库总计: {total} 条记录")
    print("\n知识库类型分布:")
    types = {}
    for doc in documents:
        t = doc["metadata"]["type"]
        types[t] = types.get(t, 0) + 1
    for t, c in sorted(types.items()):
        print(f"  - {t}: {c} 条")

    print("\n✅ 知识库初始化完成！")


if __name__ == "__main__":
    main()
