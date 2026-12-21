"""iPhUMI USB dual RGB feed for direct342."""

import os
from pathlib import Path
import plistlib
import socket
import struct
import threading
import time
import cv2
import numpy as np


def read(s, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        got = s.recv_into(view)
        if not got:
            raise EOFError("USB disconnected")
        view = view[got:]
    return data


def mux(s, command, **params):
    body = plistlib.dumps(dict(MessageType=command, ProgName="pineapple", **params))
    s.sendall(struct.pack("<4I", 16 + len(body), 1, 8, 1) + body)
    size = struct.unpack("<4I", read(s, 16))[0]
    if not 16 < size < 1024**2:
        raise ValueError("Invalid usbmuxd reply")
    return plistlib.loads(read(s, size - 16))


def connect(port):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(3)
    try:
        s.connect("/var/run/usbmuxd")
        devices = [
            d
            for d in mux(s, "ListDevices")["DeviceList"]
            if d["Properties"]["ConnectionType"] == "USB"
        ]
        if len(devices) != 1:
            raise RuntimeError(f"Expected one USB phone, found {len(devices)}")
        reply = mux(
            s, "Connect", DeviceID=devices[0]["DeviceID"], PortNumber=socket.htons(port)
        )
        if reply.get("Number") != 0:
            raise ConnectionError(f"iPhUMI USB {port}: {reply}")
        return s
    except Exception:
        s.close()
        raise


def frame(s):
    size = struct.unpack(">4I", read(s, 16))[-1]
    if not 0 < size <= 12 * 1024**2:
        raise ValueError(f"Invalid JPEG size {size}")
    buf = read(s, size)
    stamp = time.monotonic()
    bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid JPEG")
    h, w = bgr.shape[:2]
    if abs(w / h - 4 / 3) > 0.02:
        raise ValueError(f"Expected landscape 4:3, got {w}x{h}")
    return (
        stamp,
        (w, h),
        cv2.cvtColor(
            cv2.resize(bgr, (342, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        ),
    )


ROOT = Path("/dev/shm") / f"iphumi-{os.getuid()}"
PAIR = ROOT / "latest.npz"


def latest(max_age=0.2):
    """Return main RGB, ultrawide RGB and Pi receive times in monotonic seconds."""
    with np.load(PAIR, allow_pickle=False) as data:
        a, b, t = data["wrist_rgb"], data["ultrawide_rgb"], data["received"]
    if not (0 <= time.monotonic() - min(t) <= max_age and abs(t[0] - t[1]) <= 0.05):
        raise TimeoutError("No fresh iPhUMI pair")
    return a, b, t


def serve():
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if (
        ROOT.is_symlink()
        or ROOT.stat().st_uid != os.getuid()
        or ROOT.stat().st_mode & 0o077
    ):
        raise PermissionError(ROOT)
    cv2.setNumThreads(1)
    cond = threading.Condition()
    slots = [None, None]
    counts = [0, 0]

    def receive(i):
        port = 5555 + i
        while True:
            try:
                with connect(port) as s:
                    while True:
                        item = frame(s)
                        with cond:
                            slots[i] = item
                            counts[i] += 1
                            cond.notify()
            except (OSError, EOFError, RuntimeError, ValueError, cv2.error) as exc:
                with cond:
                    slots[i] = None
                print(port, exc, flush=True)
                time.sleep(2)

    for i in range(2):
        threading.Thread(target=receive, args=(i,), daemon=True).start()
    start = time.monotonic()
    pairs = 0
    while True:
        with cond:
            cond.wait_for(lambda: None is not slots[0] and None is not slots[1])
            a, b = slots
            if abs(a[0] - b[0]) > 0.05:
                slots[int(b[0] < a[0])] = None
                continue
            slots[:] = [None, None]
        tmp = ROOT / "incoming.npz"
        np.savez(tmp, wrist_rgb=a[2], ultrawide_rgb=b[2], received=[a[0], b[0]])
        os.replace(tmp, PAIR)
        pairs += 1
        now = time.monotonic()
        if now - start >= 5:
            with cond:
                fps = np.round(np.array([*counts, pairs]) / (now - start), 1)
                counts[:] = [0, 0]
            print(a[1], b[1], "fps main/wide/pair", fps, flush=True)
            start, pairs = now, 0


if __name__ == "__main__":
    serve()
