"""Does the whole loop hold together on this machine, with these input files? Every set of worlds has six goes only, so the
counts mean nothing; use a throwaway folder.

    PYTHON scripts/smoke_loop.py examples/cup-loop.json /tmp/smoke_loop       PYTHON: the one named in .venv/registration-python
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twinrsi import improve, loop  # noqa: E402

if __name__ == "__main__":
    for worlds in improve.SETS.values():
        worlds["seeds"] = worlds["seeds"][:6]
    start = time.time()
    loop.run(Path(sys.argv[1]), Path(sys.argv[2]), rounds=1)
    print(f"the loop holds together ({time.time() - start:.0f} s); the counts above mean nothing")
