"""Parameter count and batch-one FP32 forward latency of trained models.

    python benchmark.py results/teacher_s1/model.pt results/student_s1/model.pt --device cuda

Median over 5 rounds of 100 timed passes after 20 warm-ups, input 16 x 345 x 400.
Times the network forward pass only (no input preparation, no smoothing).
"""
import argparse
import time

import numpy as np
import torch

from stratakd import config as C
from stratakd.train import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4, help="CPU threads")
    a = p.parse_args()
    dev = torch.device(a.device)
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark = True
    x = torch.randn(1, C.NUM_CHANNELS, C.NUM_BLOCKS, C.TW_LEN, device=dev)
    for path in a.models:
        model = load_model(path, dev).eval()
        sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
        rounds = []
        with torch.inference_mode():
            for _ in range(5):
                for _ in range(20):
                    model(x)
                sync()
                times = []
                for _ in range(100):
                    t = time.perf_counter()
                    model(x)
                    sync()
                    times.append((time.perf_counter() - t) * 1000)
                rounds.append(np.percentile(times, [50, 95]))
        med, p95 = np.median(rounds, axis=0)
        params = sum(q.numel() for q in model.parameters())
        print(f"{path}: {params / 1e6:.2f}M parameters, {dev.type} FP32 batch 1: median {med:.1f} ms, p95 {p95:.1f} ms")


if __name__ == "__main__":
    main()
