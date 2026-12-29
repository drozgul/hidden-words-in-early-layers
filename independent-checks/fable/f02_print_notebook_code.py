"""Reviewer program (Fable, code review). Prints the code cells of a notebook; string literals and lines longer than a limit are cut."""
import json, re, sys
nb = json.load(open(sys.argv[1], encoding="utf8")); LIM = int(sys.argv[2]) if len(sys.argv) > 2 else 300
def cut(m):
    s = m.group(0); return s if len(s) <= LIM else s[:120] + f"...[{len(s)} characters cut]..." + s[-40:]
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"]); print(f"\n######## cell {i} ({c['cell_type']}, {len(src)} characters)")
    if c["cell_type"] != "code": print(src[:1500]); continue
    src = re.sub(r'"""(?:[^"\\]|\\.|"(?!""))*"""|\'\'\'(?:[^\'\\]|\\.|\'(?!\'\'))*\'\'\'|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', cut, src)
    for k, line in enumerate(src.split("\n"), 1): print(f"{k:4d}  " + (line if len(line) <= 2500 else line[:1200] + f" ...[{len(line)} characters, cut]... " + line[-300:]))
