"""常驻后端 + 网关端到端测试：用假模型验证流式进度、断开取消和取消后的下一个任务。"""
import json
import threading
import time
import unittest
import uuid
from types import SimpleNamespace

import httpx
import uvicorn
from fastapi.testclient import TestClient

from tests import _env
from app.services.car import resident_gpu as backend
from app.gateway import single_gpu as gw

BATCH_SECONDS = 0.2
BASE = f"http://127.0.0.1:{_env.BACKEND_PORT}"


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, prompts, sampling_params):
        self.calls += 1
        time.sleep(BATCH_SECONDS)
        text = json.dumps({"购买意向": "高购买意向", "判断理由": "测试"}, ensure_ascii=False)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1, 2])]) for _ in prompts]


def _write_input(rows: int) -> str:
    tag = uuid.uuid4().hex
    path = _env.TMP / f"input_{tag}.json"
    path.write_text(json.dumps([{"query": f"{tag}-{i}", "mobile": i} for i in range(rows)]), encoding="utf-8")
    return str(path)


def _wait_idle(timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not httpx.get(f"{BASE}/health", timeout=5).json()["busy"]:
            return
        time.sleep(0.05)
    raise AssertionError("backend still busy")


class ResidentStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend._llm = FakeLLM()
        config = uvicorn.Config(backend.app, host="127.0.0.1", port=_env.BACKEND_PORT, log_level="warning", lifespan="off")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 10
        while not cls.server.started:
            if time.time() > deadline:
                raise RuntimeError("backend did not start")
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=10)

    def setUp(self):
        backend._llm = FakeLLM()
        _wait_idle()

    def _body(self, rows: int, batch_size: int = 2) -> dict:
        return {"input_path": _write_input(rows), "batch_size": batch_size, "model_path": str(_env.MODEL_DIR)}

    def test_progress_is_streamed_before_completion(self):
        seen = []
        with httpx.stream("POST", f"{BASE}/car/infer_file_stream", json=self._body(6), timeout=30) as r:
            for line in r.iter_lines():
                seen.append((time.monotonic(), line))
        progress_times = [t for t, line in seen if line.startswith("[进度]")]
        done_time = next(t for t, line in seen if line == "[ALL DONE]")
        self.assertEqual(len(progress_times), 3)
        self.assertLess(progress_times[0], done_time - BATCH_SECONDS)

    def test_client_disconnect_stops_inference_and_frees_slot(self):
        body = self._body(20)
        with httpx.stream("POST", f"{BASE}/car/infer_file_stream", json=body, timeout=30) as r:
            for line in r.iter_lines():
                if line.startswith("[进度]"):
                    break
        _wait_idle(timeout=3)
        self.assertLess(backend._llm.calls, 10)
        out_path = backend._make_out_path(backend.ResidentCarInferReq(**body), [body["input_path"]], body["input_path"])
        self.assertFalse(_env.Path(out_path).exists())

    def test_sync_endpoint_and_output_config_validation(self):
        r = httpx.post(f"{BASE}/car/infer_file", json=self._body(3), timeout=30)
        self.assertEqual(r.status_code, 200, r.text)
        results = json.loads(_env.Path(r.json()["output_files"][0]).read_text(encoding="utf-8"))
        self.assertEqual([row["mobile"] for row in results], ["0", "1", "2"])
        bad = dict(self._body(1), output_config={"user": "../escape"})
        self.assertEqual(httpx.post(f"{BASE}/car/infer_file", json=bad, timeout=30).status_code, 422)

    def test_gateway_progress_and_next_task_after_cancel(self):
        def submit(client, rows):
            r = client.post("/async_submit", json={
                "industry": "car",
                "input_local_path": _write_input(rows),
                "model_params": {"model": str(_env.MODEL_DIR), "batch_size": 2},
                "upload_result_to_bos": False,
                "upload_meta_to_bos": False,
                "upload_outputs_to_bos": False,
            })
            self.assertEqual(r.status_code, 200, r.text)
            return r.json()["task_id"]

        def wait(client, task_id, predicate, timeout=20):
            deadline = time.time() + timeout
            while time.time() < deadline:
                state = client.get(f"/get/{task_id}").json()
                if predicate(state):
                    return state
                time.sleep(0.05)
            raise AssertionError(f"timeout waiting for {task_id}: {state}")

        with TestClient(gw.app) as client:
            first = submit(client, 20)
            state = wait(client, first, lambda s: (s.get("progress") or {}).get("event") == "batch_progress")
            self.assertGreater(state["progress"]["total"], 0)

            client.post(f"/cancel/{first}")
            second = submit(client, 2)
            final = wait(client, second, lambda s: s["status"] in ("done", "failed", "canceled"))
            self.assertEqual(final["status"], "done", final)
            self.assertEqual(client.get(f"/get/{first}").json()["status"], "canceled")
            self.assertLess(backend._llm.calls, 10 + 1)


if __name__ == "__main__":
    unittest.main()
