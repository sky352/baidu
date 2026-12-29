#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm


DEFAULT_MODEL = "/home/qianxiyu/.cache/huggingface/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116"
ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]


def emit_progress(progress_callback: ProgressCallback, **payload: Any) -> None:
    if progress_callback is not None:
        progress_callback(payload)


def load_input(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("输入文件必须是 list 格式")
    return data


def flatten_queries(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把每条 user 记录展开成 query 级别的数据。"""
    rows: List[Dict[str, Any]] = []
    for record in records:
        user_info = record.get("user_info") or {}
        mobile_md5 = user_info.get("mobile_md5")

        query_info = record.get("query_info") or []
        if not isinstance(query_info, list):
            continue

        for q in query_info:
            if not isinstance(q, dict):
                continue
            query = q.get("query")
            query_type = q.get("query_type")
            if not query:
                continue
            rows.append(
                {
                    "query": query,
                    "query_type": query_type,
                    "mobile_md5": mobile_md5,
                }
            )
    return rows


def build_encoder(
    model_name: str,
    device: str,
    progress_callback: ProgressCallback = None,
):
    """使用 transformers 加载 BGE 模型并做 CLS pooling + L2 normalize。"""
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        emit_progress(
            progress_callback,
            type="status",
            stage="model_loading",
            message="正在加载 embedding 模型",
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定了 cuda 但当前环境不可用")

        torch_device = torch.device(device)
        model.to(torch_device)

        emit_progress(
            progress_callback,
            type="status",
            stage="model_ready",
            message="embedding 模型加载完成",
            resolved_device=str(torch_device),
        )

        def encode_fn(
            texts: List[str],
            batch_size: int,
            progress_callback: ProgressCallback = None,
        ) -> List[List[float]]:
            all_vecs: List[List[float]] = []
            total = len(texts)
            total_batches = max((total + batch_size - 1) // batch_size, 1)
            iterator = range(0, total, batch_size)

            if progress_callback is None:
                iterator = tqdm(iterator, desc="Embedding", unit="batch")

            emit_progress(
                progress_callback,
                type="status",
                stage="embedding_started",
                message="开始生成向量",
                total_rows=total,
                total_batches=total_batches,
            )

            for batch_index, i in enumerate(iterator, start=1):
                batch = texts[i : i + batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {k: v.to(torch_device) for k, v in encoded.items()}

                with torch.no_grad():
                    out = model(**encoded)

                # BGE 推荐 CLS pooling
                embeddings = out.last_hidden_state[:, 0]
                embeddings = F.normalize(embeddings, p=2, dim=1)

                all_vecs.extend(embeddings.cpu().tolist())
                processed_rows = min(i + len(batch), total)
                emit_progress(
                    progress_callback,
                    type="progress",
                    stage="embedding",
                    current_batches=batch_index,
                    total_batches=total_batches,
                    processed_rows=processed_rows,
                    total_rows=total,
                    percent=round(processed_rows * 100 / total, 2),
                )

            return all_vecs

        return encode_fn
    except Exception as err:
        raise RuntimeError(
            "无法加载向量模型。请确认已安装 torch/transformers，并检查模型名称或路径。"
            f" 原始错误: {err}"
        )


def embed_rows(
    rows: List[Dict[str, Any]],
    encode_fn,
    batch_size: int,
    progress_callback: ProgressCallback = None,
) -> List[Dict[str, Any]]:
    queries = [row["query"] for row in rows]
    vectors = encode_fn(queries, batch_size, progress_callback=progress_callback)

    if len(vectors) != len(rows):
        raise RuntimeError("向量数量与 query 数量不一致")

    output: List[Dict[str, Any]] = []
    for row, vec in zip(rows, vectors):
        output.append(
            {
                "query": row["query"],
                "query_type": row["query_type"],
                "mobile_md5": row["mobile_md5"],
                "vector": vec,
            }
        )
    return output


def make_output_path(input_path: Path) -> Path:
    """按要求把 output 前缀加到输入文件名上，并输出为 parquet。"""
    return input_path.with_name(f"output_{input_path.stem}.parquet")


def save_parquet(
    rows: List[Dict[str, Any]],
    output_path: Path,
    compression: Optional[str] = "zstd",
    use_float16: bool = False,
) -> None:
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(rows)

    # 把 vector 列规整成 list[float]
    if use_float16:
        df["vector"] = df["vector"].apply(
            lambda x: np.asarray(x, dtype=np.float16).tolist()
        )
    else:
        df["vector"] = df["vector"].apply(
            lambda x: np.asarray(x, dtype=np.float32).tolist()
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression=compression)


def process_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    model: str = DEFAULT_MODEL,
    batch_size: int = 64,
    device: str = "auto",
    compression: Optional[str] = "zstd",
    use_float16: bool = False,
    progress_callback: ProgressCallback = None,
) -> Tuple[Path, int]:
    if output_path is None:
        output_path = make_output_path(input_path)

    emit_progress(
        progress_callback,
        type="status",
        stage="loading_input",
        message="正在读取输入文件",
    )
    records = load_input(input_path)
    emit_progress(
        progress_callback,
        type="status",
        stage="input_loaded",
        message="输入文件读取完成",
        total_records=len(records),
    )
    rows = flatten_queries(records)
    emit_progress(
        progress_callback,
        type="status",
        stage="queries_flattened",
        message="query 展平完成",
        total_rows=len(rows),
    )
    if not rows:
        raise RuntimeError("没有可用于编码的 query")

    encode_fn = build_encoder(model, device, progress_callback=progress_callback)
    output = embed_rows(
        rows,
        encode_fn,
        batch_size,
        progress_callback=progress_callback,
    )

    emit_progress(
        progress_callback,
        type="status",
        stage="saving_output",
        message="正在写入 parquet",
        output_path=str(output_path),
    )
    save_parquet(
        rows=output,
        output_path=output_path,
        compression=compression,
        use_float16=use_float16,
    )
    emit_progress(
        progress_callback,
        type="status",
        stage="output_saved",
        message="parquet 写入完成",
        output_path=str(output_path),
        total_rows=len(output),
    )

    return output_path, len(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将输入 JSON 中的 query 转成 BGE 向量并导出为 parquet"
    )
    parser.add_argument(
        "--input",
        default="/home/qianxiyu/project/embedding_task/part_0.json",
        help="输入 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出 parquet 文件路径；不填则自动为 output_前缀",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="模型名称或本地模型路径",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="编码 batch size")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto / cpu / cuda",
    )
    parser.add_argument(
        "--compression",
        default="zstd",
        choices=["snappy", "gzip", "brotli", "lz4", "zstd", "none"],
        help="parquet 压缩方式",
    )
    parser.add_argument(
        "--float16",
        action="store_true",
        help="将向量转为 float16 后再写入 parquet，可减少体积",
    )

    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None
    compression = None if args.compression == "none" else args.compression

    final_output, count = process_file(
        input_path=input_path,
        output_path=output_path,
        model=args.model,
        batch_size=args.batch_size,
        device=args.device,
        compression=compression,
        use_float16=args.float16,
    )

    print(f"完成: 共处理 {count} 条 query")
    print(f"输出文件: {final_output}")


if __name__ == "__main__":
    main()
