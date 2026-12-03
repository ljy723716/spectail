"""Websocket client for scripts/serve.py (openpi-client wire format).

Keepalive pings are off: the server runs each round inside its event loop, and the first rounds
(compilation, warm-up) can take minutes, during which a ping would time out.
"""
from __future__ import annotations

from openpi_client import msgpack_numpy
from websockets.sync.client import connect


class PolicyClient:
    def __init__(self, host="127.0.0.1", port=8000):
        uri, options = f"ws://{host}:{port}", dict(compression=None, max_size=None, open_timeout=None)
        try:
            self._socket = connect(uri, ping_interval=None, ping_timeout=None, **options)
        except TypeError:   # websockets < 14: the sync client sends no keepalive pings
            self._socket = connect(uri, **options)
        self._metadata = msgpack_numpy.unpackb(self._socket.recv())

    def get_server_metadata(self):
        return self._metadata

    def infer(self, observation):
        self._socket.send(msgpack_numpy.packb(observation))
        reply = self._socket.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"Server error:\n{reply}")
        return msgpack_numpy.unpackb(reply)

    def close(self):
        self._socket.close()
