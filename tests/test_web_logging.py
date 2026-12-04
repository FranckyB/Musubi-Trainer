from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from src.web.server import App, ToolJobs, TrainerServer
from src.web.train_queue import TrainQueue


class WebLoggingTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_browser_messages_and_http_errors_are_logged(self) -> None:
        server = TrainerServer(("127.0.0.1", 0), App(self.root / "Datasets", self.root / "Archives"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def send(body):
            return urllib.request.urlopen(urllib.request.Request(
                base + "/api/client-log", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            ))

        for level in ("info", "error"):
            with self.subTest(level=level), self.assertLogs("src.web.server", level=level.upper()) as logs:
                with send({"message": "EMA completed" if level == "info" else "Browser failure", "level": level}) as response:
                    self.assertTrue(json.load(response)["logged"])
            self.assertIn("[Web]", logs.output[0])
        for body in ({"message": ""}, {"message": "x", "level": "invalid"}, {"message": "x" * 16001}):
            with self.subTest(body_length=len(str(body))), self.assertLogs("src.web.server", level="WARNING") as logs:
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    send(body)
                self.assertEqual(caught.exception.code, 400)
                caught.exception.close()
            self.assertIn("/api/client-log [400]", logs.output[0])

    def test_tool_and_queue_messages_reach_logging(self) -> None:
        tools = ToolJobs(self.root / "Datasets")
        with self.assertLogs("src.web.server", level="INFO") as logs:
            tools._begin("caption", "Sample", 2)
            tools._note("caption", "Loading model")
            tools._progress("caption", 1, "Captioned image")
            tools._finish("caption", "Finished")
            tools._fail("caption", "Model failure")
        combined = "\n".join(logs.output)
        for message in ("started Sample", "Loading model", "Captioned image", "Finished", "Model failure"):
            self.assertIn(message, combined)
        queue = TrainQueue(self.root / "Jobs", self.root / "Datasets")
        with self.assertLogs("src.web.train_queue", level="INFO") as logs:
            queue._note("Training message")
        self.assertIn("Training message", logs.output[0])
        self.assertIn("Training message", queue.run_snapshot(0)["lines"])


if __name__ == "__main__":
    unittest.main()
