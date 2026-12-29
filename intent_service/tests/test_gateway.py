"""网关（app.gateway.single_gpu）的单元测试，不访问 BOS 和后端。"""
import time
import unittest

from pydantic import ValidationError

from tests import _env  # noqa: F401
from app.gateway import single_gpu as gw


class ProgressParseTest(unittest.TestCase):
    def test_backend_progress_format(self):
        line = "[进度] miss=2/6 | total=4/8 | batch=2 | 0.30s | QPS=6.67 | in=10 tok/s | out=5 tok/s"
        progress = gw._parse_car_progress_line(line)
        self.assertEqual((progress["processed"], progress["total"], progress["percent"]), (4, 8, 50.0))
        self.assertAlmostEqual(progress["qps"], 6.67)

    def test_legacy_format_and_non_progress(self):
        self.assertEqual(gw._parse_car_progress_line("[进度] 3/10 | batch=256")["processed"], 3)
        self.assertIsNone(gw._parse_car_progress_line("[CACHE] enabled=True hits=0"))


class OutputConfigTest(unittest.TestCase):
    def test_rejects_path_traversal(self):
        for bad in ("../etc", "a/b", "", "/abs", ".."):
            with self.assertRaises(ValidationError):
                gw.OutputConfig(user=bad)

    def test_accepts_plain_names(self):
        self.assertEqual(gw.OutputConfig(user="张三_1", project="proj-2.0").user, "张三_1")


class UrlValidationTest(unittest.TestCase):
    def test_blocks_internal_targets(self):
        for url in (
            "http://127.0.0.1/a.json",
            "http://[::1]/a.json",
            "http://0x7f000001/a.json",
            "http://2130706433/a.json",
            "http://169.254.169.254/latest",
            "http://10.1.2.3/a.json",
            "http://localhost:8090/health",
        ):
            with self.assertRaises(gw.HTTPException, msg=url):
                gw._validate_public_url(url)

    def test_allows_public_hostname(self):
        gw._validate_public_url("https://example.com/a.json")


class BosHostTest(unittest.TestCase):
    def test_trusted_hosts(self):
        self.assertTrue(gw._is_trusted_bos_host("bj.bcebos.com"))
        self.assertTrue(gw._is_trusted_bos_host("https://acg.bj.bcebos.com"))
        self.assertFalse(gw._is_trusted_bos_host("evil.com"))
        self.assertFalse(gw._is_trusted_bos_host("bcebos.com.evil.com"))

    def test_server_credentials_cannot_target_foreign_host(self):
        with self.assertRaises(RuntimeError):
            gw._bos_in_from_config(gw.InputBosConfig(host="evil.com", bucket="b"))
        gw._bos_in_from_config(gw.InputBosConfig(ak="own", sk="own", host="evil.com", bucket="b"))


class TaskStorePruneTest(unittest.TestCase):
    def setUp(self):
        self.saved = dict(gw.TASK_STORE)
        gw.TASK_STORE.clear()

    def tearDown(self):
        gw.TASK_STORE.clear()
        gw.TASK_STORE.update(self.saved)

    def test_prunes_only_expired_finished_tasks(self):
        now = time.time()
        gw.TASK_STORE.update({
            "old": {"status": "done", "finished_at": now - gw.TASK_TTL_SECONDS - 1},
            "recent": {"status": "failed", "finished_at": now},
            "running": {"status": "processing", "created_at": now - gw.TASK_TTL_SECONDS - 1},
        })
        gw._prune_task_store()
        self.assertEqual(set(gw.TASK_STORE), {"recent", "running"})


class SharedGatewayTest(unittest.TestCase):
    def test_shared_module_reuses_app(self):
        from app.gateway import shared
        self.assertIs(shared.app, gw.app)

    def test_shared_payload_drops_injected_output_config(self):
        req = gw.GatewayReq(industry="car", output_config={"user": "u"}, body={"inputObjectKey": "k"})
        payload = gw._shared_intent_payload(req, "t1")
        self.assertNotIn("output_config", payload)
        self.assertEqual(payload["prompt_id"], "car_v1")


if __name__ == "__main__":
    unittest.main()
