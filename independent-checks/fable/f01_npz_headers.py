"""Reviewer program (Fable, code review). Prints the names, shapes and types of the arrays in an npz file without loading them."""
import sys, zipfile
import numpy as np
from numpy.lib import format as fmt
for path in sys.argv[1:]:
    print(path)
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            with z.open(n) as f:
                v = fmt.read_magic(f); sh, fo, dt = fmt.read_array_header_1_0(f) if v == (1, 0) else fmt.read_array_header_2_0(f)
                print(f"  {n:28s} {str(sh):24s} {dt}  ({z.getinfo(n).file_size/1e6:.1f} MB, stored {z.getinfo(n).compress_size/1e6:.1f} MB)")
