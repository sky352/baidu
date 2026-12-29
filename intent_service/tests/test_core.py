"""推理核心（app.core.car.resident）的纯函数测试。"""
import json
import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace

from tests import _env  # noqa: F401
from app.core.car import resident as core


class IntentSanitizeTest(unittest.TestCase):
    def test_exact_and_wrapped_labels(self):
        self.assertEqual(core._sanitize_intent("高购买意向"), "高购买意向")
        self.assertEqual(core._sanitize_intent("<已购车>"), "已购车")
        self.assertEqual(core._sanitize_intent(" 低购买意向 "), "低购买意向")

    def test_invalid_output_falls_back_and_is_not_cacheable(self):
        for raw in ("1", "高购买意向 | 低购买意向", "不确定"):
            self.assertEqual(core._sanitize_intent(raw), core.INTENT_INVALID_FALLBACK)
            self.assertFalse(core._is_cacheable_prediction({"购买意向": raw}))
        self.assertEqual(core._sanitize_intent(""), "")
        self.assertTrue(core._is_cacheable_prediction({"购买意向": "已购车"}))


class QueryCacheVersionTest(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".pkl")
        os.close(fd)

    def tearDown(self):
        os.unlink(self.path)

    def test_round_trip_keeps_entries(self):
        core._save_query_cache({"q": {"购买意向": "高购买意向", "判断理由": "r"}}, self.path)
        self.assertEqual(core._load_query_cache(self.path), {"q": {"购买意向": "高购买意向", "判断理由": "r"}})

    def test_stale_version_is_ignored(self):
        with open(self.path, "wb") as f:
            pickle.dump({"__meta__": {"version": "old"}, "entries": {"q": {"购买意向": "已购车"}}}, f)
        self.assertEqual(core._load_query_cache(self.path), {})

    def test_legacy_file_is_adopted_and_invalid_labels_dropped(self):
        with open(self.path, "wb") as f:
            pickle.dump({"good": {"购买意向": "已购车"}, "bad": {"购买意向": "乱码"}}, f)
        self.assertEqual(core._load_query_cache(self.path), {"good": {"购买意向": "已购车"}})

    def test_version_tracks_prompt(self):
        original = core.build_prompt
        version = core._cache_version()
        try:
            core.build_prompt = lambda q: original(q) + "\n新增规则"
            self.assertNotEqual(core._cache_version(), version)
        finally:
            core.build_prompt = original


class RecordParsingTest(unittest.TestCase):
    def _write(self, obj):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        self.addCleanup(os.unlink, path)
        return path

    def test_integer_mobile_in_every_layout(self):
        layouts = [
            {"品牌": [{"query": "q", "mobile": 138, "mobile_md5": None}]},
            [{"query": "q", "mobile": 138}],
            [{"query_info": [{"query": "q"}], "mobile": 138}],
        ]
        for obj in layouts:
            records = core._parse_car_records_from_json(self._write(obj))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["mobile"], "138")
            self.assertEqual(records[0]["day"], 1)

    def test_dedupe(self):
        rows = [
            {"brand": "b", "day": 1, "query": "q", "mobile": "1"},
            {"brand": "b", "day": 1, "query": "q", "mobile": "1"},
            {"brand": "b", "day": 0, "query": "q", "mobile": "1"},
            {"brand": "", "day": 1, "query": "q"},
        ]
        self.assertEqual(len(core._dedupe_records(rows)), 2)


class HelpersTest(unittest.TestCase):
    def test_parse_model_json(self):
        self.assertEqual(core.parse_model_json('```json\n{"购买意向": "已购车"}\n```'), {"购买意向": "已购车"})
        self.assertEqual(core.parse_model_json('前缀 {"a": 1} 后缀'), {"a": 1})
        self.assertEqual(core.parse_model_json(""), {})

    def test_output_token_count(self):
        output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3])])
        self.assertEqual(core._output_token_count(output), 3)
        self.assertEqual(core._output_token_count(None), 0)

    def test_char_truncation_without_tokenizer(self):
        batch = [{"query": "x" * (core.QUERY_FALLBACK_MAX_CHARS + 10)}]
        prompts, _ = core._prepare_batch_prompts(batch, None, 8192)
        self.assertTrue(batch[0]["_query_truncated"])
        self.assertNotIn("x" * (core.QUERY_FALLBACK_MAX_CHARS + 1), prompts[0])


if __name__ == "__main__":
    unittest.main()
