"""Paper 1, run 5.14: the second calculations of tests 14 to 26 with one correction (29 December 2026).

The three frozen programs of the second calculation took curved quotation marks as letters. In one prompt of the 13B model
(“Bridge Orange”), they did not recognize the accepted answer "orange", and test 25 became 21.3 instead of 20.2 points.
The main analysis was right. The frozen programs stay unchanged; this program starts them with the corrected rule.

Run it with:  <python> -I scripts/p1_run514_second_corrected.py ["second" or "amendment3" or "amendment4"]
"""
import os
import sys

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRONG, RIGHT = "[^0-9a-z\\u00c0-\\uffff]+", "[^0-9a-z\\u00c0-\\u1fff\\u2c00-\\uffff]+"          # without U+2000 to U+2BFF: signs
FILES = {"second": "p1_run514_second.py", "amendment3": "p1_run514_amendment3_second.py",
         "amendment4": "p1_run514_amendment4_second.py"}

chosen = [sys.argv[1]] if len(sys.argv) > 1 else list(FILES)
for key in chosen:
    path = os.path.join(P1, "scripts", FILES[key])
    source = open(path, encoding="utf8").read()
    assert source.count(WRONG) == 1, "the frozen program has changed"
    print("==", FILES[key])
    sys.argv = [path]
    exec(compile(source.replace(WRONG, RIGHT), path, "exec"), {"__name__": "__main__", "__file__": path})
