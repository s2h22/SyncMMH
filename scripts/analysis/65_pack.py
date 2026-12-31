"""Archives of a release folder: mocap.zip and one pose_<model>_<2d|3d>.zip per model, then a test of the archives:
every archive is read back, unpacked into an empty folder with metadata.xlsx, and 63_validate.py runs on that copy.
-> DATA/zip/*.zip and DATA/zip/SHA256SUMS
Usage: 65_pack.py DATA [STEP]   (same environment as 63_validate.py)"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1].rstrip("/")
out = root + "/zip"
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
parts = {"mocap": "mocap"}
for m in sorted(os.listdir(root + "/pose")):
    for k in sorted(os.listdir(f"{root}/pose/{m}")):
        parts[f"pose_{m}_{k}"] = f"pose/{m}/{k}"
sums = []
for name, folder in parts.items():
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(f"{root}/{folder}") for f in fs)
    with zipfile.ZipFile(f"{out}/{name}.zip", "w", zipfile.ZIP_STORED) as z:  # the .npz files are compressed already
        for f in files:
            z.write(f, os.path.relpath(f, root))
    h = hashlib.sha256(open(f"{out}/{name}.zip", "rb").read()).hexdigest()
    sums.append(f"{h}  {name}.zip")
    print(f"{name}.zip {len(files)} files {os.path.getsize(f'{out}/{name}.zip') / 1e6:.0f} MB", flush=True)
open(out + "/SHA256SUMS", "w").write("\n".join(sums) + "\n")
with tempfile.TemporaryDirectory(dir=os.path.dirname(root)) as t:
    n = 0
    for name in parts:
        with zipfile.ZipFile(f"{out}/{name}.zip") as z:
            assert z.testzip() is None, name
            z.extractall(t + "/data")
            n += len(z.namelist())
    have = sum(len(fs) for d, _, fs in os.walk(root) if not d.startswith(out) and d != root)
    assert n == have, (n, have)
    shutil.copy(root + "/metadata.xlsx", t + "/data/metadata.xlsx")
    r = subprocess.run([sys.executable, HERE + "/63_validate.py", t + "/data", *sys.argv[2:]], capture_output=True, text=True)
    print(r.stdout[-600:])
    print("archives hold", n, "files; the unpacked copy", "passed" if r.returncode == 0 else "FAILED", "the validation")
    sys.exit(r.returncode)
