"""A sealed batch is graded once. Whoever has seen its answers cannot sit it again with something else."""

from datetime import datetime, timezone
from .common import load, dump, require


def sit(book, candidate, grade):
    """Grade ``candidate`` (a dict of hashes that pins everything under test) and enter it in ``book``.

    The same candidate gets its old result back. A different one is refused: a result has been seen, so the batch is
    practice material from then on. The entry is made before grading, so an aborted attempt is on record too."""
    rows = load(book) if book.exists() else []
    for row in rows:
        if row["candidate"] == candidate and "result" in row:
            return row["result"]
    require(
        all(row["candidate"] == candidate for row in rows),
        f"{book} has already been used for another candidate: seal a new batch",
    )
    rows.append(dict(candidate=candidate, opened=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    dump(book, rows)
    rows[-1]["result"] = grade()
    dump(book, rows)
    return rows[-1]["result"]
