#!/bin/bash
# The MuJoCo tests with the interpreter named in .venv/registration-python. pytest is borrowed from .venv (pure Python).
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
read -r python < "$root/.venv/registration-python"
site="$("$root/.venv/bin/python" -c 'import os, pytest; print(os.path.dirname(os.path.dirname(pytest.__file__)))')"
borrow="$(mktemp -d)"
trap 'rm -r "$borrow"' EXIT
for name in pytest _pytest pluggy iniconfig packaging pygments; do
    [[ -e "$site/$name" ]] && ln -s "$site/$name" "$borrow/$name"
done
cd "$root"
PYTHONPATH="$borrow:$root" PYTHONDONTWRITEBYTECODE=1 "$python" -m pytest -q -p no:cacheprovider "${@:-tests/test_engine.py}"
