# Runner for the browser-pasted notebook cell built by kaggle/build_cell.ps1.
# The cell extracts a tarball to /tmp/ov (files/ = repo overlay, cmds.txt =
# one shell command per line, pip.txt = extra packages) and execs this file.
import os, shutil, subprocess, sys, time, urllib.request, zipfile, io

WORK, REPO, OV = "/kaggle/working", "/tmp/KAN", "/tmp/ov"
os.makedirs(f"{WORK}/logs", exist_ok=True)

def sh(cmd, log):
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    with open(f"{WORK}/logs/{log}", "w") as f:
        p = subprocess.Popen(cmd, shell=True, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line); f.write(line)
        p.wait()
    print(f"[exit {p.returncode}, {time.time() - t0:.1f}s]", flush=True)
    return p.returncode

data = urllib.request.urlopen("https://github.com/Eswar0811/KAN/archive/refs/heads/main.zip").read()
shutil.rmtree(REPO, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(data)).extractall("/tmp")
os.rename("/tmp/KAN-main", REPO)
shutil.copytree(f"{OV}/files", REPO, dirs_exist_ok=True)
print("overlaid:", sorted(os.path.relpath(os.path.join(d, f), f"{OV}/files") for d, _, fs in os.walk(f"{OV}/files") for f in fs))

os.makedirs(f"{REPO}/data/la_fibernet", exist_ok=True)
urllib.request.urlretrieve("https://raw.githubusercontent.com/fsahli/FiberNet/master/data/LA_model.vtk",
                           f"{REPO}/data/la_fibernet/LA_model.vtk")
pip = open(f"{OV}/pip.txt").read().split()
if pip:
    sh(f"{sys.executable} -m pip install -q " + " ".join(pip), "pip.log")
sh("nvidia-smi || true", "nvidia_smi.log")

status = {}
for i, cmd in enumerate(c for c in open(f"{OV}/cmds.txt").read().splitlines() if c.strip()):
    status[cmd] = sh(cmd, f"{i:02d}.log")
if os.path.isdir(f"{REPO}/results"):
    shutil.copytree(f"{REPO}/results", f"{WORK}/results", dirs_exist_ok=True)
with open(f"{WORK}/logs/status.txt", "w") as f:
    f.writelines(f"{rc}\t{c}\n" for c, rc in status.items())
print("\nSTATUS\n" + "\n".join(f"{rc}\t{c}" for c, rc in status.items()))
