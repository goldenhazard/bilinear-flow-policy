"""Lets the benchmark test your policy. Copy this file to your own project: it needs only NumPy and Python 3.8 or later.

    from policy_server import serve

    def act(obs, first):      # first: this is the first step of an episode
        return my_policy(obs["proprio"], obs["goal"], obs["corner"])      # the next actions (any number, action size)

    serve(act, observations=["proprio", "goal", "corner"], name="my_policy")

Then, in the environment of the simulator:  bfp-benchmark push_cube_d1 --policy http://localhost:8000
All actions that `act` returns are executed before it is asked again.
"""
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np


def serve(act, observations, name, port=8000, host="127.0.0.1"):
    """Answers until the program is stopped. observations: the parts that `act` reads, see docs/data.md."""
    make_server(act, observations, name, port, host).serve_forever()


def make_server(act, observations, name, port=8000, host="127.0.0.1"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version, disable_nagle_algorithm = "HTTP/1.1", True  # one connection for all steps, without delays

        def do_GET(self):
            self.answer(json.dumps({"name": name, "observations": list(observations)}).encode())

        def do_POST(self):
            with np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"])))) as parts:
                obs = {part: parts[part] for part in parts.files}
            first = bool(obs.pop("first"))
            body = io.BytesIO()
            np.save(body, np.asarray(act(obs, first), dtype=np.float32))
            self.answer(body.getvalue())

        def answer(self, body):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return HTTPServer((host, port), Handler)
