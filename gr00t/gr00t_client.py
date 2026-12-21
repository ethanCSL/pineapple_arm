"""Minimal client for Isaac-GR00T's PolicyServer (ZMQ REQ/REP, msgpack-numpy).

Needs pyzmq, msgpack and msgpack-numpy only, so it also runs on the Pi.
"""

import msgpack
import msgpack_numpy
import zmq


class Gr00tClient:
    def __init__(self, host="127.0.0.1", port=5555, timeout_ms=2000):
        self.address = f"tcp://{host}:{port}"
        self.timeout_ms = timeout_ms
        self.context = zmq.Context.instance()
        self._connect()

    def _connect(self):
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.address)

    def call(self, endpoint, data=None):
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(msgpack.packb(request, default=msgpack_numpy.encode))
            reply = msgpack.unpackb(
                self.socket.recv(), object_hook=decode_numeric, raw=False
            )
        except zmq.error.Again:
            # A timed-out REQ socket cannot send again.
            self.socket.close()
            self._connect()
            raise
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"GR00T server: {reply['error']}")
        return reply

    def ping(self):
        return self.call("ping")

    def get_action(self, observation):
        action, _info = self.call(
            "get_action", {"observation": observation, "options": None}
        )
        return action

    def close(self):
        self.socket.close()


def decode_numeric(obj):
    if obj.get(b"kind") in (b"O", "O"):
        raise ValueError("Object arrays refused")
    return msgpack_numpy.decode(obj)
