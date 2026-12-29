"""Check AFTER looking at the author's p1_sensory_numbers.py: rerun part12.py with the author's planet rule for
control words: a shown word counts as planet unless it is a prompt word or a form of the PROMPT'S hidden word
(forms of the control word itself are NOT removed). usage: python -I part1_author_rule.py 7B|13B [drop-self]"""
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
src = (here / "part12.py").read_text()
old = "if not ex(p) and not (len(w) >= 4 and forms[p][:4] == w[:4])}"
new = "if not ex(p) and forms[p][:4] != SUN[:4]}"
assert old in src
src = src.replace(old, new).replace('    sun = x["hidden"].lower()\n', '    sun = x["hidden"].lower()\n    SUN = sun\n')
src = src.replace('part12-{M}.json', 'part12-{M}-author-rule.json')
if "self" in sys.argv:
    src = src.replace("if s >= 0 and s != p:", "if s >= 0:")
g = {"__file__": str(here / "part12.py")}
exec(compile(src, "part12-variant", "exec"), g)
