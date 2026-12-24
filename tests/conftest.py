import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small matrices: many threads make these tests several times slower
