"""Paper 1, run 5.14: takes the result file of Colab, checks it and puts the parts into results/run 5.14.

Run it with:  <python> -I scripts/p1_run514_receive.py "<zip file>" <7B or 13B> <first characters of the SHA-256 that Colab printed>
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(P1, "results", "run 5.14")
source, model, expected = sys.argv[1:4]
assert model in ("7B", "13B") and len(expected) >= 12, "give at least 12 characters of the SHA-256"
digest = hashlib.sha256(open(source, "rb").read()).hexdigest()
print(os.path.getsize(source), "bytes, SHA-256", digest)
assert digest.startswith(expected.lower()), "the file is not the one that Colab printed"
target = os.path.join(FOLDER, f"p1-run514-{model}-only.zip")
assert not os.path.exists(target), "this result is already here"
shutil.copyfile(source, target)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for name in z.namelist():
        base = os.path.basename(name)
        assert base == name and (base.startswith(f"p1-run514-{model}-") or base == "p1-run514-info.json"), name
        new = base.replace("info.json", f"info-{model}.json")
        assert not os.path.exists(os.path.join(FOLDER, new)), new
        with open(os.path.join(FOLDER, new), "wb") as f:
            f.write(z.read(name))
print(json.dumps(json.load(open(os.path.join(FOLDER, f"p1-run514-info-{model}.json"), encoding="utf8")), indent=1))
for name in sorted(os.listdir(FOLDER)):
    if name.startswith(f"p1-run514-{model}-") and name.endswith(".npz"):
        data = np.load(os.path.join(FOLDER, name))
        print(name, {k: data[k].shape for k in data.files})
