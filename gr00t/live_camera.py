"""Live observations for direct342. Caller provides time-aligned state."""

import time
import numpy as np
from iphone_usb import latest
from direct342 import observation


def live_observation(state_at, task):
    main, wide, t = latest()
    return observation(main, wide, state_at(float(t.mean())), task), t


if __name__ == "__main__":
    previous = None
    stats = []
    for _ in range(30):
        a, b, t = latest()
        if previous is None or min(t - previous) > 0:
            stats.append([1000 * abs(t[1] - t[0]), 1000 * (time.monotonic() - min(t))])
            previous = t
        time.sleep(0.1)
    print(
        "fresh pairs",
        len(stats),
        "receive skew / age ms p50,p95",
        np.percentile(stats, [50, 95], axis=0),
    )
    for name, im in zip(("main", "wide"), (a, b)):
        print(
            name,
            im.shape,
            im.dtype,
            "brightness p5,p50,p95",
            np.percentile(im, [5, 50, 95]),
        )
