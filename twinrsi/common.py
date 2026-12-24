import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, data):
    path = Path(path)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(payload)
    os.replace(f.name, path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, records):
    for rel, value in records.items():
        p = (root / rel).resolve()
        require(
            p.is_relative_to(root.resolve()) and p.is_file() and sha(p) == value,
            f"Missing or changed input: {rel}",
        )


def close(a, b, tol=1e-6):
    """Same structure, same words, numbers within ``tol``. Results of BLAS differ in the last digits between thread
    counts and machines; comparing hashes of recomputed numbers made honest recomputations fail."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if type(a) in (int, float) and type(b) in (int, float):
        return abs(a - b) <= tol
    return type(a) is type(b) and a == b
