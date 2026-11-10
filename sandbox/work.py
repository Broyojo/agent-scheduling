"""Synthetic tool kernels with a fixed amount of work, so contention shows up as a longer runtime."""
import sys

mode, n = sys.argv[1], int(sys.argv[2])
if mode == "cpu":
    # Pure-Python compute: core-bound with a small working set.
    x = 0
    for i in range(n * 1_000_000):
        x += i * i % 7
    print(x)
elif mode == "membw":
    # Streaming copies over 2x64 MB arrays (far larger than any cache): bound by memory bandwidth.
    import numpy as np

    a = np.ones(8 * 1024 * 1024)
    b = np.empty_like(a)
    for _ in range(n):
        np.copyto(b, a)
        np.copyto(a, b)
    print(float(a[0]))
else:
    raise SystemExit(f"unknown mode {mode}")
