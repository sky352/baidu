def extract_queries(data, limit=200):
    results = []
    for user in data:
        qlist = user.get("query_info", [])
        for q in qlist:
            query = (q.get("query") or "").strip()
            query_type = (q.get("query_type") or "").strip()
            if not query:
                continue
            results.append({
                "query": query,
                "query_type": query_type
            })
            if len(results) >= limit:
                return results
    return results
import json
with open("input/stock_intent_test_200.json", "r", encoding="utf-8") as f:
    data = json.load(f)

queries = extract_queries(data, limit=200)

with open("input_200.json", "w", encoding="utf-8") as f:
    json.dump(queries, f, ensure_ascii=False, indent=2)
