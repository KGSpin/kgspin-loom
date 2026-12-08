"""Shared pytest fixtures.

Adds ``src`` to the path (so tests run without an editable install) and provides
a ``loom_db`` fixture that always skips: loom owns no database, so tests that
need a live graph store do not run here, and the pure unit tests run anywhere.

Paths outside this repo are resolved by :mod:`tests.sibling_paths` (env var →
sibling checkout → skip), never hard-coded to one developer's machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sibling_paths import (  # noqa: E402  (needs the sys.path line above)
    DEMO_CORPUS_ENV,
    PARITY_CORPUS,
    demo_corpus,
    skip_reason,
)

CORPUS_ROOT = REPO / "tests" / "fixtures"

#: An operator-supplied full corpus, or ``None``. Env var only — see
#: :func:`sibling_paths.demo_corpus`. Tests that need it skip when it is absent,
#: naming ``LOOM_DEMO_CORPUS`` in the skip message.
DEMO_CORPUS = demo_corpus()

__all__ = [
    "CORPUS_ROOT",
    "DEMO_CORPUS",
    "DEMO_CORPUS_ENV",
    "PARITY_CORPUS",
    "REPO",
    "skip_reason",
]


@pytest.fixture
def loom_db():
    """Live-store fixture — always skips: loom is DB-agnostic.

    loom ships no database client or schema; the database, the connection and the
    by-id reads belong to a graph store implementing the interface. The
    ``@pytest.mark.live_db`` tests that depend on a resolved store therefore skip
    here. The pure join/stitch/serialize unit tests need no store and run unaffected.
    """
    pytest.skip(
        "loom is DB-agnostic; live-store tests need a graph store implementing the interface"
    )
