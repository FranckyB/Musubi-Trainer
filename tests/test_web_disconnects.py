from __future__ import annotations

import unittest
from unittest.mock import Mock

from src.web.datasets import DatasetError
from src.web.server import TrainerHandler


class WebDisconnectTests(unittest.TestCase):
    def handler(self) -> TrainerHandler:
        handler = object.__new__(TrainerHandler)
        handler.path = "/api/machine"
        handler.close_connection = False
        handler._local_host = Mock(return_value=True)
        handler._route = Mock()
        handler._json = Mock()
        return handler

    def test_disconnect_does_not_attempt_an_error_response(self) -> None:
        for error in (BrokenPipeError, ConnectionResetError):
            with self.subTest(error=error):
                handler = self.handler()
                handler._route.side_effect = error()
                with self.assertLogs("src.web.server", level="DEBUG") as logs:
                    handler._dispatch("GET")
                handler._json.assert_not_called()
                self.assertTrue(handler.close_connection)
                self.assertIn("Client disconnected", logs.output[0])

    def test_disconnect_while_sending_error_or_denial_is_handled(self) -> None:
        for route_error in (DatasetError("Invalid input.", 400), RuntimeError("Failed.")):
            with self.subTest(error=route_error):
                handler = self.handler()
                handler._route.side_effect = route_error
                handler._json.side_effect = BrokenPipeError()
                handler._dispatch("GET")
                self.assertEqual(handler._json.call_count, 1)
                self.assertTrue(handler.close_connection)
        handler = self.handler()
        handler._local_host.return_value = False
        handler._json.side_effect = ConnectionResetError()
        handler._dispatch("GET")
        handler._route.assert_not_called()
        self.assertTrue(handler.close_connection)

    def test_other_errors_still_return_the_expected_status(self) -> None:
        for error, status in ((DatasetError("Invalid input.", 400), 400), (RuntimeError("Failed."), 500)):
            with self.subTest(status=status):
                handler = self.handler()
                handler._route.side_effect = error
                handler._dispatch("GET")
                handler._json.assert_called_once_with(status, {"error": str(error)})
                self.assertFalse(handler.close_connection)

    def test_response_write_disconnect_is_not_retried(self) -> None:
        handler = self.handler()
        handler._json = TrainerHandler._json.__get__(handler)
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.wfile = Mock()
        handler.wfile.write.side_effect = BrokenPipeError()
        handler._route.side_effect = lambda _: handler._json(200, {"gpu": {}})
        handler._dispatch("GET")
        handler.send_response.assert_called_once_with(200)
        handler.wfile.write.assert_called_once()
        self.assertTrue(handler.close_connection)


if __name__ == "__main__":
    unittest.main()
