import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from conveyor_capture.eventlog import CentralSender, EventLogger


def _server():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(json.loads(body))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, received


def _wait(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_events_written_and_sent_to_central(tmp_path):
    srv, received = _server()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/events"
        logger = EventLogger(tmp_path, "line-7", snapshots=False, central_url=url)
        logger.write({"kind": "trigger", "values": ["Q1"]})
        assert _wait(lambda: len(received) == 1)
        logger.close()
    finally:
        srv.shutdown()
    assert received[0]["line_id"] == "line-7" and received[0]["values"] == ["Q1"]
    lines = next(tmp_path.glob("events-*.jsonl")).read_text().splitlines()
    assert json.loads(lines[0])["kind"] == "trigger"


def test_offline_events_are_spooled_and_resent(tmp_path):
    spool = tmp_path / "spool.jsonl"
    sender = CentralSender("http://127.0.0.1:9/unreachable", spool, timeout_s=0.5)
    sender.send({"kind": "trigger", "n": 1})
    assert _wait(spool.exists)
    sender.close()

    srv, received = _server()
    try:
        sender2 = CentralSender(f"http://127.0.0.1:{srv.server_address[1]}/", spool)
        assert _wait(lambda: len(received) == 1)
        sender2.close()
    finally:
        srv.shutdown()
    assert received[0]["n"] == 1
    assert not spool.exists()
