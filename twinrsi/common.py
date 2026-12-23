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
