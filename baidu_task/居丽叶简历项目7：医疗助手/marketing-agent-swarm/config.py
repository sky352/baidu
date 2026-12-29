# LLM API config (OpenAI-compatible endpoint)
LLM_CONFIG = {
    "api_key": "",
    "model_name": "doubao-seed-1-6-flash-250828",
    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    "temperature": 0.7,
    "max_tokens": 8192,
}

# Mem0 API config (Long-term memory)
MEM0_CONFIG = {
    "api_key": "",
}

# 数据源配置
DATABASE_CONFIG = {
    "type": "sqlite",              # sqlite / hive / clickhouse
    "sqlite_path": "./data/marketing.db",
    # "hive_host": "hive.example.com",
    # "clickhouse_host": "clickhouse.example.com",
}

# 建模配置
MODELING_CONFIG = {
    "default_algorithm": "xgboost",
    "cv_folds": 5,
    "test_ratio": 0.2,
    "random_state": 42,
}
