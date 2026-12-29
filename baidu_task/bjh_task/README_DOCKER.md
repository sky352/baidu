# BJH Task Docker 使用指南

## 快速开始

### 1. 构建镜像

```bash
cd task/bjh_task
docker-compose build
```

### 2. 运行爬虫（仅爬取标题，不需要 GPU）

```bash
# 使用 docker-compose
docker-compose run --rm bjh-crawler

# 或者直接 docker run
docker run --rm -v $(pwd):/app bjh-task:latest \
    python bjh_title_crawler.py --input bjh_infos.json --output bjh_titles_cache.json --workers 20
```

### 3. 运行分类器（需要 GPU + vLLM）

```bash
# 使用 docker-compose（自动挂载 GPU）
docker-compose run --rm bjh-task \
    python bjh_industry_classifier.py \
    --input bjh_infos.json \
    --output bjh_result.json \
    --mode offline-full \
    --tp-size 2

# 测试少量数据
docker-compose run --rm bjh-task \
    python bjh_industry_classifier.py \
    --input bjh_infos.json \
    --output bjh_result.json \
    --limit 100
```

### 4. 进入容器交互式调试

```bash
docker-compose run --rm bjh-task bash
```

## 常用命令

| 任务 | 命令 |
|------|------|
| 仅爬取标题 | `python bjh_title_crawler.py --input bjh_infos.json --output bjh_titles_cache.json` |
| 完整流程（爬虫+分类） | `python bjh_industry_classifier.py --mode offline-full --input bjh_infos.json` |
| 仅分类（已有标题缓存） | `python bjh_industry_classifier.py --mode offline --input bjh_infos.json` |
| 限制处理数量 | `--limit 1000 --start 0` |
| 指定 GPU 数量 | `--tp-size 2` |

## 目录结构

```
bjh_task/
├── bjh_infos.json          # 输入：作者信息
├── bjh_titles_cache.json   # 中间产物：爬取的标题缓存
├── bjh_result.json         # 输出：分类结果
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 注意事项

1. **GPU 支持**：分类器需要 NVIDIA GPU，确保已安装 `nvidia-container-toolkit`
2. **模型路径**：默认模型路径为 `/home/qianxiyu/Qwen3-30B-A3B-Instruct-2507`，请根据实际情况修改
3. **内存要求**：vLLM 推理建议 GPU 显存 >= 40GB（双卡 A100/A800）