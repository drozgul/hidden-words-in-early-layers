"""Reviewer program (Fable, code review). The saved 13B lens (16-bit numbers, every layer divided by its largest number): how many numbers of a layer are so small that 16 bits cannot hold them exactly
(below 6.1e-5 = coarser steps; 0 = lost)? Only four layers are read (memory map, about 50 MB each).     Run:  python -I f13_lens_file_precision.py"""
import os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); J = np.load(os.path.join(P1, "results", "run 5.10", "13B", "lens", "p1-run510-13B-J-lens-average-f16.npy"), mmap_mode="r"); print("lens file:", J.shape, J.dtype)
for l in (0, 12, 24, 38):
    a = np.abs(np.asarray(J[l], np.float32)); d = np.abs(np.diag(np.asarray(J[l], np.float32))); n2 = float((a.astype(np.float64) ** 2).sum()); small = a < 6.1e-5; lost = float((a[small].astype(np.float64) ** 2).sum()) / n2
    print(f"layer {l:2d}: largest {a.max():.3f} | middle value {np.median(a):.2e} | exactly 0: {100 * (a == 0).mean():.2f}% | below 6.1e-5 (coarse steps): {100 * small.mean():.1f}% of the numbers, they carry {100 * lost:.4f}% of the squared size | diagonal: middle {np.median(d):.3f}, share of the squared size on the diagonal {100 * float((d.astype(np.float64) ** 2).sum()) / n2:.1f}%")
