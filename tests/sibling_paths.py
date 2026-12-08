"""Resolution of paths OUTSIDE this repo, for tests that may skip without them.

Four test sites used to hard-code one developer's absolute checkout path
(``/Users/<name>/repos/...``). That is a silent single-machine dependency: on
any other machine the path simply does not exist, the test skips, and the skip
is indistinguishable from "nothing to run here".

Resolution order for each helper below:

1. an explicit environment variable — the operator points at their checkout;
2. a sibling of THIS repo (``<repo>/../<name>``) — the conventional
   side-by-side layout, machine-independent;
3. ``None`` — the caller skips, and :func:`skip_reason` gives it a message that
   names the env var so the skip explains how to make it run.

Nothing here reaches the network and nothing here is required: the loom suite is
green with every one of these absent, which is the acceptance condition.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIBLINGS = REPO.parent

#: env var -> the sibling checkout each helper resolves.
CORE_SRC_ENV = "KGSPIN_CORE_SRC"
DEMO_CORPUS_ENV = "LOOM_DEMO_CORPUS"


def _resolve(env_var: str, sibling: Path | None) -> Path | None:
    """The env-var path if set and present, else the sibling if present, else None."""
    override = os.environ.get(env_var, "").strip()
    if override:
        path = Path(override).expanduser()
        return path if path.exists() else None
    return sibling if sibling is not None and sibling.exists() else None


def core_src() -> Path | None:
    """``kgspin-core``'s ``src`` dir, for the tests that check conformance to it.

    loom's PRODUCTION code never imports kgspin-core (deliberate dependency
    inversion); only the conformance tests do, and only to assert loom satisfies
    core's frozen Protocols.
    """
    return _resolve(CORE_SRC_ENV, SIBLINGS / "kgspin-core" / "src")


def demo_corpus() -> Path | None:
    """A full two-lens ``world-graph-v0`` corpus, if the operator supplied one.

    Deliberately env-var ONLY — no sibling fallback. A consumer's corpus is
    generated against ITS manifest vocabulary, and pointing loom's suite at one
    implicitly would make the suite's result depend on another checkout's
    generator state. Loom's own default parity corpus lives in-repo at
    :data:`PARITY_CORPUS`.
    """
    override = os.environ.get(DEMO_CORPUS_ENV, "").strip()
    if not override:
        return None
    path = Path(override).expanduser()
    return path if path.exists() else None


def has_demo_corpus() -> bool:
    """True iff :func:`demo_corpus` resolved a directory holding a manifest."""
    root = demo_corpus()
    return root is not None and (root / "manifest.json").exists()


def skip_reason(env_var: str, what: str) -> str:
    """The message a skipping test shows — names the env var that would run it."""
    return f"{what} not present; set {env_var} to a checkout to run this test"


#: loom's OWN parity corpus — in-repo, canonical format names, no sibling needed.
PARITY_CORPUS = REPO / "tests" / "fixtures" / "parity_corpus"
