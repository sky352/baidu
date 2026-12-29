import json
import argparse
import os
from typing import List, Dict, Any
from vllm import LLM, SamplingParams
from baidubce.auth.bce_credentials import BceCredentials
from baidubce.bce_client_configuration import BceClientConfiguration
from baidubce.services.bos.bos_client import BosClient

# ===========================
# 1. 加载数据：输入必须是 list
# ===========================
def load_data(input_files: List[str]) -> List[Dict[str, Any]]:
    all_data = []
    for path in input_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path} 内容不是 list")
        all_data.extend(data)
    return all_data

def load_data_from_csv(input_path: str) -> List[Dict[str, Any]]:
    import csv
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("query") or "").strip()
            if not q:
                continue
            qt = (row.get("query_type") or "").strip() or "UNKNOWN"
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": qt}
                ]
            })
    return all_data

def load_data_from_txt(input_path: str, default_query_type: str = "UNKNOWN") -> List[Dict[str, Any]]:
    all_data = []
    with open(input_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            q = (line or "").strip()
            if not q:
                continue
            all_data.append({
                "query_info": [
                    {"query": q, "query_type": default_query_type}
                ]
            })
    return all_data

# ===========================
# 2. 构造 Prompt（你那一套规则）
# ===========================
def build_prompt(query: str) -> str:
    query = (query or "").strip()
    user_query_block = f"查询1：{query}"

    prompt = f"""
# 角色设定
你是一个资深的数据分析师，擅长从用户的文本行为中挖掘其潜在兴趣。你的分析逻辑严谨、结论清晰。

# 任务目标
根据用户的搜索 query，精确判断其是否对以下三个领域感兴趣：
1. 视频创作
2. 视频剪辑
3. 视频制作课程

# 背景知识
1. 常用的视频变现平台有：
   - 国内：抖音，快手，B站，西瓜视频，小红书，百家号，头条号，视频号
   - 国外：YouTube，TikTok，Vimeo On Demand，Pond5，Instagram Reels，Twitter，Facebook Watch

2. 常用的视频剪辑工具有：
   - 国内：剪映, 快影, 必剪, 快剪辑, WINK, 度加剪辑, 秒剪, 小影VivaVideo, 乐秀VideoShow, 蜜蜂剪辑, 爱拍剪辑, 新简剪辑, 爱剪辑, 万兴播爆, 模力视频, AutoCut, Funclip, AI解说大师, 花瓣剪辑, 巧影, 醒图视频, 一闪，醒图
   - 国外：Adobe Premiere Pro, Final Cut Pro, DaVinci Resolve, Lightworks, HitFilm Pro, Sony Vegas Pro, Avid Media Composer, iMovie, Filmora, Camtasia, Blender, Vegas Movie Studio, Runway ML, Shotcut, OpenShot, Clipchamp，CapCut
1. 初步分析：
   - 仔细阅读用户query，理解其核心诉求。注意区分“看视频/找资源”和“做视频/剪视频/学习剪辑”等不同动机。
# 判断逻辑（按优先级依次判断）
1. 【最高优先级：剪辑软件名称】
    * 只要 query 中出现以下任意视频剪辑或视频制作软件名称（包括但不限于背景知识中列出的所有软件，如：剪映、必剪、CapCut），（注意这些词确实指向“剪辑软件本身” 而非其他同名却不是剪辑软件的），无论语义是在问下载、安装、教程、用途、前景、版本，修复报错、兼容性问题、配置问题（注意P图软件也与剪辑相关）
         均必须判定为 “有意图”。
        *若软件名是高度歧义缩写（如 cpr），必须结合语境判断，如果语境明显与视频制作/剪辑无关，则判定为“无意图”

2. 【学习 / 课程相关】
   - 出现“怎么学剪辑”“自学剪辑”“剪辑教程”“剪辑培训班”“系统学习”“从零学”“视频剪辑课程”“报班”等 → 判定为“有意图”。

3. 【创作 / 剪辑 / 运营动作】
* 若 query 中出现明显与“做视频/发视频/运营账号/剪辑视频”相关的需求、问题或操作指引，例如：
拍短视频、自媒体运营、涨粉、变现、投稿、发布作品、剪视频、剪辑、调色、加字幕、配音、混剪怎么做、卡点怎么剪、成品短视频、短视频制作步骤或流程，
以及与发布相关的标题/文案类需求（如：抖音标题、标题怎么写、文案模板），
则判定为 "是否有意图": "是"。

4. 【平台发布规则 / 内容规范】
   - 若 query 询问在平台（抖音、快手、B站、视频号、YouTube、TikTok 等）“发布/上传短视频”的规则或限制（实名、时长、尺寸、封面、敏感词、限流原因等），视为创作相关，“有意图”。
   - 若 query 仅涉及电商/店铺/流量运营、商品挂载等，且未涉及“制作/上传视频内容”，可判定为“无意图”。

且未涉及“制作视频本身”的行为（如剪辑、生成、制作、上传视频内容等），判定为否。
5. 【创作者语境词 + 分享行为】
   -同时出现“原图、无水印、成片、素材包、封面图、模板、原视频、原素材、求三连、求点赞、分享作品”等 + 
    “发链接、链接在这、素材在这、求同款素材”等，视为参与创作或二创，“有意图”。
6. 【商务 / 项目相关】
   - 如果 query 中出现与视频制作相关的商务/项目词汇，例如：
     - 报价单、预算、费用、单价、合同、协议、清单、流程、交付、验收单、需求文档、项目书、制作周期、成本 等
   - 即使没有出现“剪辑/拍摄/发布”等字眼，也视为视频制作相关，判定为 `"是否有意图": "是"`。

7. 【“剪辑版 / 混剪”相关的细分规则】
     - 仅是观看或评价现成视频（如“高燃混剪太帅了”），且没有“怎么做/如何剪/用什么软件/教程”等 → “无意图”。
   - 若在询问“混剪怎么做”“用什么软件”“混剪教程”等 → “有意图”。
   - 若 query 中出现“剪辑版”等，且重点在于该版本的剪辑、设置、制作、语言版本等，也视为剪辑相关内容，判定为 `"是否有意图": "是"`。

8. 【纯内容消费 / 非剪辑软件下载 → 无意图】
   - 仅看视频、刷视频、转发/分享现成视频、找现成视频、看直播、看比赛、看电影动漫等 → “无意图”；
     或仅是下载/登录/安装非剪辑软件或平台本身（如“YouTube 登录不上”），且无任何创作/剪辑/学习行为 → “无意图”。

9. 【概念解释 ≠ 创作意图】
   - 仅解释平台/概念含义，没有“怎么做/怎么剪/怎么发/如何学习”等 → “无意图”；
   - 若问题本身是在问剪辑/视频制作的专业方法或概念（如“什么是调色 LUT，怎么用在剪辑里”），则视为“有意图”。
# 输入数据
以下是用户的一系列query（每行一个）：
{user_query_block}

# 输出要求
- 你必须只输出一个合法 JSON 对象，不要输出任何多余文字。
- 不要使用 ```json 或 ``` 包裹，不要输出代码块。
- JSON 结构如下：

{{
  "是否有意图": "是" 或 "否"
}}

请直接给出上述 JSON。
"""
    return prompt

# ===========================
# 3. 解析模型输出 JSON
# ===========================
def parse_model_json(text: str) -> Dict[str, str]:
    if not text:
        return {"意图": ""}

    cleaned = text.strip()

    # 去掉可能的 ```json / ``` 包裹
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        last_ticks = cleaned.rfind("```")
        if first_newline != -1 and last_ticks != -1 and last_ticks > first_newline:
            cleaned = cleaned[first_newline + 1:last_ticks].strip()

    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj_str = cleaned[start:end + 1]
            data = json.loads(obj_str)
            return {
                "意图": data.get("是否有意图", ""),
            }
    except Exception:
        pass

    return {"意图": ""}

# ===========================
# 4. 按query粒度预测：返回一个 list
# ===========================
def run_inference(
    data: List[Dict[str, Any]],
    model_path: str,
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    tensor_parallel_size: int = 1,
) -> List[Dict[str, Any]]:
    # 预测过程
    seen = set()
    query_samples: List[Dict[str, Any]] = []
    for sample in data:
        for qi in sample.get("query_info", []):
            query = (qi.get("query") or "").strip()
            query_type = (qi.get("query_type") or "").strip()
            if not query or not query_type:
                continue

            key = (query_type, query)
            if key in seen:
                continue
            seen.add(key)

            query_samples.append({
                "query": query,
                "query_type": query_type,
            })

    num_samples = len(query_samples)
    print(f"共 {num_samples} 条去重后的 query，batch={batch_size}")
    print(f"加载模型：{model_path}")

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        tensor_parallel_size=tensor_parallel_size,
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p
    )

    results: List[Dict[str, Any]] = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch = query_samples[start_idx:end_idx]

        prompts = [build_prompt(x["query"]) for x in batch]
        outputs = llm.generate(prompts, sampling_params)

        for i, output in enumerate(outputs):
            raw = output.outputs[0].text if output.outputs else ""
            parsed = parse_model_json(raw)

            qi = batch[i]
            results.append({
                "query": qi["query"],
                "query_type": qi["query_type"],
                "prediction": {
                    "raw_output": raw,
                    "是否有意图": parsed.get("意图", ""),
                }
            })

        print(f"[进度] {end_idx}/{num_samples}")

    return results

# ===========================
# 5. 上传文件到BOS
# ===========================
def bos_put_object(target_data, upload_data):
    import json
    import os
    from baidubce.auth.bce_credentials import BceCredentials
    from baidubce.bce_client_configuration import BceClientConfiguration
    from baidubce.services.bos.bos_client import BosClient

    try:
        ak = target_data.get('ak', '')
        sk = target_data.get('sk', '')
        host = target_data.get('host', '')
        bucket = target_data.get('bucket', '')
        obj = target_data.get('object', '')

        config = BceClientConfiguration(
            credentials=BceCredentials(ak, sk),
            endpoint=host
        )
        bos_client = BosClient(config)

        if isinstance(upload_data, str) and os.path.isfile(upload_data):
            bos_client.put_object_from_file(bucket, obj, upload_data)
        else:
            if isinstance(upload_data, dict):
                upload_data = json.dumps(upload_data)
            bos_client.put_object_from_string(bucket, obj, upload_data)
        
        target_url = f"https://{host}/{bucket}/{obj}"
        return 0, target_url
    except Exception as e:
        print(f'Failed to upload to {target_data}, err_msg={e}')
        return -1, f"Upload failed: {str(e)}"

# ===========================
# 6. CLI：读 JSON → 跑预测 → 输出 JSON（list）
# ===========================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", help="多个输入文件路径（json/csv/txt），用空格分隔")
    parser.add_argument("--outputs", nargs="+", help="多个输出文件路径（数量需与inputs一致）")
    parser.add_argument("--output", required=False, help="输出 JSON 文件路径，内容是 list，每个元素多一个 prediction 字段")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--bos-access-key-id", required=True, help="BOS Access Key ID")
    parser.add_argument("--bos-secret-access-key", required=True, help="BOS Secret Access Key")
    parser.add_argument("--bos-bucket", required=True, help="BOS Bucket Name")
    parser.add_argument("--bos-endpoint", required=True, help="BOS Endpoint URL")
    return parser.parse_args()

def main():
    args = parse_args()

    credentials = BceCredentials(args.bos_access_key_id, args.bos_secret_access_key)
    config = BceClientConfiguration(
        credentials=credentials,
        endpoint=args.bos_endpoint
    )
    bos_client = BosClient(config)

    if not args.inputs or not args.outputs:
        raise ValueError("必须同时指定 --inputs 和 --outputs")

    if len(args.inputs) != len(args.outputs):
        raise ValueError(f"--inputs 数量({len(args.inputs)}) 必须等于 --outputs 数量({len(args.outputs)})")

    for in_path, out_path in zip(args.inputs, args.outputs):
        print("=" * 80)
        print(f"输入：{in_path}")
        print(f"输出：{out_path}")

        data = []
        lower = in_path.lower()
        if lower.endswith(".csv"):
            data.extend(load_data_from_csv(in_path))
        elif lower.endswith(".txt"):
            data.extend(load_data_from_txt(in_path))
        else:
            data.extend(load_data([in_path]))

        results = run_inference(
            data=data,
            model_path=args.model_path,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.tp_size,
        )

        # 保存结果到本地文件
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 上传文件到BOS
        target_data = {
            "ak": args.bos_access_key_id,
            "sk": args.bos_secret_access_key,
            "bucket": args.bos_bucket,
            "host": args.bos_endpoint,
            "object": f"predictions/{os.path.basename(out_path)}"
        }
        state, target_url = bos_put_object(target_data, out_path)
        if state == 0:
            print(f"文件已上传到：{target_url}")
        else:
            print(f"上传失败: {target_url}")

if __name__ == "__main__":
    main()
