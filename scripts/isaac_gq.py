"""Optional SSH/gq wrapper for the three Isaac-only steps of twin run --fresh."""

import os, re, shlex, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
host = os.environ["TWIN_HOST"]
work = os.environ["TWIN_REMOTE"]
python = os.environ["TWIN_ISAAC"]
pool = os.environ.get("TWIN_POOL", "pro6000")
for val in (host, work, python, pool):
    if not re.fullmatch(r"[A-Za-z0-9_./@-]+", val) or val.startswith("-") or ".." in val.split("/"):
        raise ValueError("invalid remote path or host")
if not work.startswith("/") or work == "/" or not python.startswith("/"):
    raise ValueError("absolute dedicated remote directory and Isaac Python required")
ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]


def remote(args):
    return subprocess.check_output(
        ssh + [host, shlex.join(list(map(str, args)))], text=True, timeout=45
    )


def relative(p):
    name = Path(p).resolve().relative_to(root).as_posix()
    if not re.fullmatch(r"runs/[a-zA-Z0-9_./-]+", name):
        raise ValueError("use a project-local runs/ directory")
    return name


args = sys.argv[1:]
if len(args) < 4 or args[0] != "-m":
    raise ValueError("only TwinRSI Isaac jobs supported")
mod = args[1]
if mod == "twinrsi.lab" and len(args) == 5 and args[4] == "--station":
    folder, out = map(relative, args[2:4])
    from pxr import Sdf

    layer = Sdf.Layer.OpenAsAnonymous(str(root / folder / "station.usda"))
    stage = relative((root / folder / layer.subLayerPaths[1]).parent)
    inputs = [folder, stage]
    argv = [folder, out, "--station"]
elif mod == "twinrsi.isaac" and len(args) == 6 and args[4] == "--spp" and args[5].isdigit():
    folder, out = map(relative, args[2:4])
    inputs = [folder]
    argv = [folder, out, *args[4:]]
elif mod == "twinrsi.physics" and len(args) == 6 and args[2] == "run":
    folder, traces, out = map(relative, args[3:])
    inputs = [folder, traces]
    argv = ["run", folder, traces, out]
else:
    raise ValueError("unsupported worker")
if (root / out).exists():
    raise ValueError("destination exists")
files = [f"twinrsi/{n}.py" for n in ["__init__", "common", "dynamics", "lab", "isaac", "physics"]]
for name in inputs:
    path = root / name
    if (path / "job.json").is_file():
        import json

        data = json.loads((path / "job.json").read_text())
        selected = [*data["files"], "job.json"]
    elif (path / "audit.json").is_file():
        import json

        selected = [*json.loads((path / "audit.json").read_text())["files"], "audit.json"]
    else:
        selected = ["asset.usda", "asset.json", "station.usda"]
    for f in selected:
        item = path / f
        if (
            not item.is_file()
            or not item.resolve().is_relative_to(path)
            or Path(f).is_absolute()
            or ".." in Path(f).parts
        ):
            raise ValueError(f)
        files.append(name + "/" + f)
remote(["mkdir", "-p", work])
remote(["test", "!", "-e", work + "/" + out])
rsync = ["rsync", "-rt", "--safe-links", "-e", shlex.join(ssh)]
subprocess.run(rsync + ["-R", "--", *files, f"{host}:{work}/"], cwd=root, check=True)
status = remote(
    [
        "gq",
        "submit",
        "-g",
        "1",
        "-m",
        "6" if mod == "twinrsi.physics" else "14",  # GB; the arm replay renders nothing
        "-H",
        pool,
        "-n",
        "twin_" + mod.split(".")[-1],
        "-t",
        "12m",
        "-C",
        work,
        "--",
        "env",
        "PYTHONPATH=.",
        "PYTHONNOUSERSITE=1",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        python,
        "-Bu",
        "-m",
        mod,
        *argv,
    ]
)
print(status, flush=True)
job = re.search(r"#([0-9]+)", status).group(1)
deadline = time.time() + 3600 * float(os.environ.get("TWIN_WAIT_H", 2))
while True:
    if time.time() > deadline:
        raise RuntimeError(f"job {job} still {state}: it stays in the queue, fetch {out} later or cancel it with gq")
    result = remote(["gq", "show", job])
    state = re.search(r"(?m)^state\s+(\S+)", result).group(1)
    if state == "done":
        break
    if state in ("failed", "cancelled", "canceled", "timeout", "error", "killed", "lost"):
        raise RuntimeError(f"job {job} {state}")
    time.sleep(4)
(root / out).parent.mkdir(exist_ok=True, parents=True)
subprocess.run(rsync + ["--", f"{host}:{work}/{out}/", str(root / out) + "/"], check=True)
