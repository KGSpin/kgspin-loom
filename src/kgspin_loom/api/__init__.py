"""HTTP/streaming surface for loom.

Two concerns live here:

* :class:`LoomAPI` — the application-facing facade over an injected store client (search,
  lazy-load, master selectors). Defined in :mod:`kgspin_loom._api_loom` and
  re-exported here so ``from kgspin_loom.api import LoomAPI`` is unchanged.
* :mod:`kgspin_loom.api.sse` — the resumable graph-of-graphs expansion SSE stream
  Framework-agnostic; yields SSE-formatted strings a caller
  wires to any ASGI/WSGI response.

(The SSE submodule is imported lazily — ``from kgspin_loom.api.sse import …`` —
so importing :class:`LoomAPI` does not pull the engine stack.)

* :class:`~kgspin_loom.api.loom_service.LoomServiceAdapter` — the adapter that
  conforms to ``kgspin-core``'s frozen ``LoomService`` Protocol,
  so core can wire loom as its persist/read service at Tier-2. Importable directly
  from :mod:`kgspin_loom.api.loom_service` to avoid the ``LoomAPI`` dependency stack.
"""

from kgspin_loom._api_loom import LoomAPI, MasterTableSpec
from kgspin_loom.api.loom_service import GraphEdge, LoomServiceAdapter, MasterCandidate

__all__ = ["LoomAPI", "LoomServiceAdapter", "MasterCandidate", "MasterTableSpec", "GraphEdge"]
