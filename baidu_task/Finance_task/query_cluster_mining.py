#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Query cluster mining for positive-enriched finance query themes."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import jieba
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


def normalize_text(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\s+", "", text)
    return text


def is_valid_finance_query(query: Dict[str, Any], finance_only: bool = True) -> bool:
    du = query.get("du", -1)
    if not isinstance(du, (int, float)) or du < 0:
        return False
    if not finance_only:
        return True
    query_type = str(query.get("query_type") or "").strip()
    return query_type.split("|")[0] == "金融"


def iter_query_records(data: List[Dict[str, Any]], finance_only: bool = True) -> Iterable[Dict[str, Any]]:
    for user in data:
        label = 1 if int(user.get("label", 0) or 0) == 1 else 0
        user_info = user.get("user_info") or {}
        user_id = str(user_info.get("user_id") or "")
        for query in user.get("query_info") or []:
            if not is_valid_finance_query(query, finance_only=finance_only):
                continue
            text = normalize_text(query.get("query"))
            if not text:
                continue
            yield {
                "query": text,
                "label": label,
                "user_id": user_id,
                "query_type": str(query.get("query_type") or ""),
                "date": str(query.get("date") or ""),
                "log_source": str(query.get("log_source") or ""),
            }


def dedup_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    bucket: Dict[str, Dict[str, Any]] = {}
    for record in records:
        key = record["query"]
        if key not in bucket:
            bucket[key] = {
                "query": key,
                "pos_query_count": 0,
                "neg_query_count": 0,
                "pos_users": set(),
                "neg_users": set(),
                "query_types": Counter(),
                "examples": [],
            }
        item = bucket[key]
        if record["label"] == 1:
            item["pos_query_count"] += 1
            item["pos_users"].add(record["user_id"])
        else:
            item["neg_query_count"] += 1
            item["neg_users"].add(record["user_id"])
        if record["query_type"]:
            item["query_types"][record["query_type"]] += 1
        if len(item["examples"]) < 3:
            item["examples"].append(record)
    return list(bucket.values())


def tokenizer(text: str) -> List[str]:
    words = [w.strip() for w in jieba.lcut(text) if w.strip()]
    chars = []
    for size in (2, 3, 4):
        chars.extend(text[i : i + size] for i in range(max(0, len(text) - size + 1)))
    return words + chars


def choose_cluster_count(n: int, requested: int) -> int:
    if requested > 0:
        return min(requested, max(2, n))
    return max(20, min(300, int(math.sqrt(n) * 2)))


def top_terms_for_cluster(vectorizer: TfidfVectorizer, centers: np.ndarray, cluster_id: int, top_k: int = 12) -> List[str]:
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    center = centers[cluster_id]
    top_indices = np.argsort(center)[::-1][:top_k]
    return [str(feature_names[i]) for i in top_indices if center[i] > 0]


def build_cluster_summary(
    records: List[Dict[str, Any]],
    labels: np.ndarray,
    vectorizer: TfidfVectorizer,
    centers: np.ndarray,
    min_pos_queries: int,
    min_total_queries: int,
) -> List[Dict[str, Any]]:
    global_pos = sum(r["pos_query_count"] for r in records)
    global_neg = sum(r["neg_query_count"] for r in records)
    global_ratio = global_pos / max(global_neg, 1)

    clusters: Dict[int, Dict[str, Any]] = defaultdict(
        lambda: {
            "queries": [],
            "pos_query_count": 0,
            "neg_query_count": 0,
            "pos_users": set(),
            "neg_users": set(),
            "query_types": Counter(),
        }
    )
    for record, cluster_id in zip(records, labels):
        cluster = clusters[int(cluster_id)]
        cluster["queries"].append(record)
        cluster["pos_query_count"] += record["pos_query_count"]
        cluster["neg_query_count"] += record["neg_query_count"]
        cluster["pos_users"].update(record["pos_users"])
        cluster["neg_users"].update(record["neg_users"])
        cluster["query_types"].update(record["query_types"])

    summaries = []
    for cluster_id, cluster in clusters.items():
        pos = cluster["pos_query_count"]
        neg = cluster["neg_query_count"]
        total = pos + neg
        ratio = pos / max(neg, 1)
        lift = ratio / max(global_ratio, 1e-12)
        pos_rate = pos / max(total, 1)
        cluster["queries"].sort(
            key=lambda r: (r["pos_query_count"] / max(r["neg_query_count"], 1), r["pos_query_count"] + r["neg_query_count"]),
            reverse=True,
        )
        top_positive_queries = [
            {
                "query": r["query"],
                "pos_query_count": r["pos_query_count"],
                "neg_query_count": r["neg_query_count"],
                "pos_user_count": len(r["pos_users"]),
                "neg_user_count": len(r["neg_users"]),
            }
            for r in cluster["queries"][:30]
        ]
        all_examples = sorted(
            cluster["queries"],
            key=lambda r: r["pos_query_count"] + r["neg_query_count"],
            reverse=True,
        )[:30]
        summaries.append(
            {
                "cluster_id": cluster_id,
                "is_positive_cluster": bool(lift > 1 and pos >= min_pos_queries and total >= min_total_queries),
                "confidence_lift": round(lift, 4),
                "pos_neg_ratio": round(ratio, 6),
                "global_pos_neg_ratio": round(global_ratio, 6),
                "pos_rate": round(pos_rate, 6),
                "pos_query_count": pos,
                "neg_query_count": neg,
                "total_query_count": total,
                "unique_query_count": len(cluster["queries"]),
                "pos_user_count": len(cluster["pos_users"]),
                "neg_user_count": len(cluster["neg_users"]),
                "top_terms": top_terms_for_cluster(vectorizer, centers, cluster_id),
                "top_query_types": cluster["query_types"].most_common(8),
                "top_positive_queries": top_positive_queries,
                "frequent_queries": [
                    {
                        "query": r["query"],
                        "pos_query_count": r["pos_query_count"],
                        "neg_query_count": r["neg_query_count"],
                    }
                    for r in all_examples
                ],
            }
        )
    summaries.sort(key=lambda x: (x["is_positive_cluster"], x["confidence_lift"], x["pos_query_count"]), reverse=True)
    return summaries


def write_llm_prompt(clusters: List[Dict[str, Any]], output_path: Path, top_clusters: int, sample_queries: int) -> None:
    selected = [c for c in clusters if c["is_positive_cluster"]][:top_clusters]
    lines = [
        "# 正向 query 簇人群画像总结 Prompt",
        "",
        "请根据下面每个正向 query 簇，总结：1）人群画像；2）核心关键词；3）可落地判断规则；4）容易误伤的负样本；5）是否能挖掘出类似‘股民’这样的泛化特征。",
        "",
    ]
    for cluster in selected:
        lines.append(f"## cluster_{cluster['cluster_id']} lift={cluster['confidence_lift']} pos={cluster['pos_query_count']} neg={cluster['neg_query_count']}")
        lines.append(f"top_terms: {', '.join(cluster['top_terms'])}")
        lines.append("query 样本：")
        for query in cluster["top_positive_queries"][:sample_queries]:
            lines.append(f"- {query['query']}（pos={query['pos_query_count']}, neg={query['neg_query_count']}）")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/ssd3/qianxiyu/task/Finance_task/test_sample.json")
    parser.add_argument("--output-dir", default="/ssd3/qianxiyu/task/Finance_task/query_cluster_mining")
    parser.add_argument("--clusters", type=int, default=0)
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--min-pos-queries", type=int, default=3)
    parser.add_argument("--min-total-queries", type=int, default=10)
    parser.add_argument("--top-positive-clusters", type=int, default=30)
    parser.add_argument("--include-non-finance", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(input_path.read_text(encoding="utf-8"))
    raw_records = list(iter_query_records(data, finance_only=not args.include_non_finance))
    records = dedup_records(raw_records)
    texts = [r["query"] for r in records]

    cluster_count = choose_cluster_count(len(texts), args.clusters)
    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer,
        token_pattern=None,
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=True,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(texts)
    model = MiniBatchKMeans(n_clusters=cluster_count, random_state=42, batch_size=4096, n_init="auto")
    labels = model.fit_predict(matrix)

    summaries = build_cluster_summary(
        records=records,
        labels=labels,
        vectorizer=vectorizer,
        centers=model.cluster_centers_,
        min_pos_queries=args.min_pos_queries,
        min_total_queries=args.min_total_queries,
    )

    global_pos = sum(r["pos_query_count"] for r in records)
    global_neg = sum(r["neg_query_count"] for r in records)
    positive_clusters = [c for c in summaries if c["is_positive_cluster"]]
    result = {
        "config": vars(args),
        "stats": {
            "raw_query_records": len(raw_records),
            "unique_queries": len(records),
            "cluster_count": cluster_count,
            "global_pos_query_count": global_pos,
            "global_neg_query_count": global_neg,
            "global_pos_neg_ratio": round(global_pos / max(global_neg, 1), 6),
            "positive_cluster_count": len(positive_clusters),
        },
        "clusters": summaries,
    }

    (output_dir / "query_cluster_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_llm_prompt(
        positive_clusters,
        output_dir / "positive_cluster_llm_prompt.md",
        top_clusters=args.top_positive_clusters,
        sample_queries=20,
    )

    lines = [
        "# Query Cluster Mining Summary",
        "",
        f"- raw_query_records: {len(raw_records)}",
        f"- unique_queries: {len(records)}",
        f"- cluster_count: {cluster_count}",
        f"- global_pos_neg_ratio: {global_pos / max(global_neg, 1):.6f}",
        f"- positive_cluster_count: {len(positive_clusters)}",
        "",
        "## Top Positive Clusters",
        "",
    ]
    for cluster in positive_clusters[: args.top_positive_clusters]:
        lines.append(
            f"### cluster_{cluster['cluster_id']} lift={cluster['confidence_lift']} "
            f"pos={cluster['pos_query_count']} neg={cluster['neg_query_count']} "
            f"pos_users={cluster['pos_user_count']} neg_users={cluster['neg_user_count']}"
        )
        lines.append(f"top_terms: {', '.join(cluster['top_terms'])}")
        lines.append("queries:")
        for query in cluster["top_positive_queries"][:10]:
            lines.append(f"- {query['query']}（pos={query['pos_query_count']}, neg={query['neg_query_count']}）")
        lines.append("")
    (output_dir / "query_cluster_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))
    for cluster in positive_clusters[:10]:
        print(
            f"cluster_{cluster['cluster_id']} lift={cluster['confidence_lift']} "
            f"pos={cluster['pos_query_count']} neg={cluster['neg_query_count']} terms={','.join(cluster['top_terms'][:6])}"
        )


if __name__ == "__main__":
    main()
