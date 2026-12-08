"""Metadata-driven cross-corpus join engine.

This package turns loom's cross-corpus join from implicit, hard-coded logic
into a *spec compiler* + *backend adapter* pair that consume the portable
Join-Spec contract from :mod:`kgspin_interface.join_spec`.

Layers:

* :mod:`kgspin_loom.engine.compiler` — the capability-driven compiler. Given a
  :class:`~kgspin_interface.join_spec.JoinSpec` and a backend's
  :class:`~kgspin_interface.join_spec.BackendCapabilities`, it resolves every
  required join primitive to Native / Degrade / Reject and emits an abstract
  :class:`~kgspin_loom.engine.compiler.ExecutionPlan` (push-down vs multi-pass
  vs reject), with a fail-fast circuit breaker bounding the degraded path.
* :mod:`kgspin_loom.engine.adapters` — concrete backend adapters implementing
  the :class:`~kgspin_interface.join_spec.EngineAdapter` Protocol. The first
  target is SurrealDB (``native_graph`` capability profile).

Domain-agnostic contract: this package hard-codes **no** industry vocabulary
(no "financial", "clinical", "company", "pharma", no SIC families). Every
type/edge/field label is a free string supplied by the lens author through the
contract. This is verified by ``tests/test_domain_agnostic_audit.py``.
"""
