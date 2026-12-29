# 汽车购买意向分析脚本 - BOS 版本

基于大语言模型的用户购买意向分析工具，支持从 BOS 读取输入、处理后上传结果。

## 功能说明

根据用户搜索 query，将其分类为以下四类：
- **已购车人群**：明确体现车辆已在使用中
- **高购买意向**：处于购车决策阶段，关注价格、对比等
- **中购买意向**：有兴趣但仍在评估阶段
- **低购买意向**：泛品牌认知，无明显购车信号

## 环境依赖

```bash
pip install vllm transformers bce-python-sdk json_repair
```

## BOS 配置

在脚本中填写或通过环境变量设置：

```bash
export BCE_ACCESS_KEY_ID="你的AK"
export BCE_SECRET_ACCESS_KEY="你的SK"
export BCE_BOS_ENDPOINT="bj.bcebos.com"
```

## 输入格式

支持两种 JSON 格式：

**格式1：品牌分组**
```json
{
  "品牌A": [{"mobile": "xxx", "query": "xxx", "day": "xxx"}, ...],
  "品牌B": [...]
}
```

**格式2：打平列表**
```json
[
  {"brand": "品牌A", "mobile": "xxx", "query": "xxx", "day": "xxx"},
  ...
]
```

## 输出格式

在原始数据基础上增加 `result` 字段：
```json
[
  {
    "mobile": "xxx",
    "query": "xxx",
    "result": {
      "购买意向": "高购买意向",
      "判断理由": "关注价格优惠"
    }
  },
  ...
]
```

## 使用方法

### 基本命令

```bash
python car_analyse_bos.py \
    --input "bos://bucket/path/to/input.json" \
    --model-path /path/to/model
```

### 支持的 BOS 路径格式

```
# 简化格式
bos://bucket/path/to/file.json

# HTTPS 格式（标准 BOS 链接）
https://bj.bcebos.com/bucket/path/to/file.json?authorization=...
```

### 双卡运行示例

```bash
CUDA_VISIBLE_DEVICES=4,5 python car_analyse_bos.py \
    --input "bos://acg-algo-public/car_analyse/input/dingtang_0302.json" \
    --model-path /home/qianxiyu/Qwen3-30B-A3B-Instruct-2507 \
    --tp-size 2 \
    --batch-size 512
```

## 参数说明

| 参数 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `--input` | ✅ | - | 输入 BOS 路径 |
| `--output` | ❌ | 自动生成 | 输出 BOS 路径，默认在文件名前加 `output_` |
| `--model-path` | ✅ | - | 模型路径 |
| `--batch-size` | ❌ | 512 | 批处理大小 |
| `--max-tokens` | ❌ | 128 | 最大生成 token 数 |
| `--temperature` | ❌ | 0.0 | 采样温度 |
| `--top-p` | ❌ | 1.0 | Top-p 采样 |
| `--tp-size` | ❌ | 1 | Tensor parallel size（GPU 数量） |

## 输出路径规则

输入：`bos://bucket/path/to/file.json`  
输出：`https://bj.bcebos.com/bucket/path/to/output_file.json`

## 相关文件

- `car_analyse_bos.py` - 主脚本
- `bos_manager.py` - BOS 操作封装类
- `upload_to_bos.py` - 本地文件上传工具