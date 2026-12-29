# baidu_task

`/home/qianxiyu/task` 下各业务项目的源码与中小型数据汇总。

## 包含内容

- 源码与文档：`.py` / `.sh` / `.md` / `.yaml` / `.yml` / `.toml` / `.cfg` / `.ini` / `.ipynb` / `.html` / `.js` / `.css` / `Dockerfile` / `LICENSE` / `*.lock`
- 数据文件：`.json` / `.jsonl` / `.csv` / `.xlsx` / `.txt` / `.docx` / `.pdf` / `.pptx` / `.parquet` / `.pkl` 等（单文件 < 50MB）

## 未包含内容

- 单文件 >= 50MB 的大文件、压缩包（`*.zip` / `*.tar*` / `*.gz`）、日志（`*.log`）、`*.db`、`*.pyc`
- 目录：`output/`、`outputs/`、`output */`、`data/`、`dataset/`、`checkpoints/`、`checkpoint-*/`、`__pycache__/`、`.pytest_cache/`、`.git/`、`.venv/`、`logs/`
- `LoongFlow/`：已直接放在本仓库根目录，不在此目录重复

## 项目列表

| 目录 | 说明 |
| --- | --- |
| `Finance_task/` | 金融/股票相关 prompt、聚类与推荐评估脚本 |
| `K_12_task/` | K12 课程意图识别脚本与数据 |
| `app_classify_task/` | App 分类脚本与评测结果 |
| `bjh_task/` | 行业/股票作者分类与抓取脚本 |
| `call_analyse_task/` | 通话意图分析脚本 |
| `car_analyse_task/` | 汽车相关分析脚本与测试输入 |
| `car_indus/` | 汽车行业 query 处理脚本 |
| `decorate/` | 装修行业分类脚本与输出 |
| `education_task/` | 教育 prompt 优化脚本 |
| `feature_examples/` | 特征工程示例与配置 |
| `lianghua/` | 量化模型切换脚本 |
| `medix-agent-swarm-tests/` | medix agent 测试用例 |
| `prompt_opt/` | prompt 优化相关代码与配置 |
| `select_video/` | 视频筛选脚本 |
| `take_pic_task/` | 图片/视频任务脚本 |
| `video_take/` | 视频选取脚本 |
| `yangsheng_task/` | 中医养生意图数据集与优化脚本 |
| `居丽叶简历项目7：医疗助手/` | 医疗助手项目（MediX） |
| `枳云K12教育/` | 枳云 K12 教育资料与提示词 |

> 注：部分配置文件中的 API Key 已做脱敏处理（替换为 `REDACTED`）。
