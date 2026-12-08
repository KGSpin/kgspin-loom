"""``ReadTimeSnapper`` — the read-time snapping entry point over the port.

The single object a caller uses to resolve surfaces to masters at read time over an
injected :class:`~kgspin_interface.graph_store.GraphStore`. It composes the snapping
pieces, re-homed onto the port:

  * candidate-gen — :class:`PortCandidateProvider` (one bulk read, in-memory index,
    no N+1 / no per-surface port call);
  * matching — :class:`SnappingEngine` (EXACT live incl. private-company name/alias; FUZZY
    gated behind ``SnapConfig.enable_fuzzy`` — default OFF);
  * trust — :mod:`kgspin_loom.snapping.trust` positive allowlist, applied as each
    snap is rendered into a read-time :class:`BridgedEntityView`;
  * the dry-run blast-radius — :func:`kgspin_loom.snapping.audit.blast_radius`.

It holds NO query string and never writes the store: snapping is read-time,
reversible canonicalization over loom's own view. Construction does the one sanctioned ``GraphQuery()`` bulk read; ``snap`` /
``snap_many`` are pure in-memory thereafter.
"""

from __future__ import annotations

from kgspin_loom.snapping.audit import blast_radius
from kgspin_loom.snapping.bridged_view import BridgedEntityView, bridge_resolution
from kgspin_loom.snapping.config import SnapConfig
from kgspin_loom.snapping.engine import SnappingEngine
from kgspin_loom.snapping.models.resolution import Resolution
from kgspin_loom.snapping.normalize import NormalizationPolicy, scoped_policy
from kgspin_loom.snapping.port_candidates import PortCandidateProvider
from kgspin_loom.snapping.trust import TrustPolicy


class ReadTimeSnapper:
    """Resolve surfaces to masters at read time over an injected ``GraphStore``."""

    def __init__(
        self,
        store,
        *,
        config: SnapConfig | None = None,
        type_policy=None,
        trust_policy: TrustPolicy | None = None,
        alias_map: dict[str, str] | None = None,
        normalization_policy: NormalizationPolicy | None = None,
    ) -> None:
        # ``alias_map`` is the caller's alias-kind → exact-key-type table
        # (registry kinds are deployment vocabulary;
        # loom's default carries only the generic legal_name/strong_alias kinds).
        # ``normalization_policy``: the caller's suffix tiers for THIS snapper only.
        # ``None`` keeps the process default (env override, else EMPTY). It is in force
        # while the master index is built and on every propose / snap.
        self.normalization_policy = normalization_policy
        with scoped_policy(normalization_policy):
            self.provider = PortCandidateProvider(store, policy=type_policy,
                                                  alias_map=alias_map)
        self.engine = SnappingEngine(self.provider, config=config or SnapConfig())
        self.trust_policy = trust_policy

    @classmethod
    def from_view(
        cls,
        view,
        *,
        config: SnapConfig | None = None,
        type_policy=None,
        trust_policy: TrustPolicy | None = None,
        alias_map: dict[str, str] | None = None,
        normalization_policy: NormalizationPolicy | None = None,
    ) -> "ReadTimeSnapper":
        """Build from an already-read :class:`GraphView` (no further store call)."""
        self = cls.__new__(cls)
        self.normalization_policy = normalization_policy
        with scoped_policy(normalization_policy):
            self.provider = PortCandidateProvider.from_view(view, policy=type_policy,
                                                            alias_map=alias_map)
        self.engine = SnappingEngine(self.provider, config=config or SnapConfig())
        self.trust_policy = trust_policy
        return self

    # -- propose (the raw Resolution, pre-trust) ---------------------------
    def propose(
        self,
        surface: str,
        *,
        surface_type: str = "",
        corroboration_status: str = "uncorroborated",
    ) -> Resolution:
        with scoped_policy(getattr(self, "normalization_policy", None)):
            return self.engine.propose(
                surface,
                surface_type=surface_type,
                original_corroboration_status=corroboration_status,
            )

    def propose_many(self, surfaces: list[dict]) -> list[Resolution]:
        with scoped_policy(getattr(self, "normalization_policy", None)):
            return self.engine.propose_many(surfaces)

    # -- snap (the read-time bridged view, trust applied) ------------------
    def snap(
        self,
        surface: str,
        *,
        surface_type: str = "",
        corroboration_status: str = "uncorroborated",
    ) -> BridgedEntityView:
        """Snap one surface → a read-time :class:`BridgedEntityView` (trust applied)."""
        resolution = self.propose(
            surface, surface_type=surface_type, corroboration_status=corroboration_status
        )
        return bridge_resolution(resolution, trust_policy=self.trust_policy)

    def snap_many(self, surfaces: list[dict]) -> list[BridgedEntityView]:
        return [
            bridge_resolution(r, trust_policy=self.trust_policy)
            for r in self.propose_many(surfaces)
        ]

    # -- dry-run blast-radius (emit before any live snap) ------------------
    def blast_radius(self, surfaces: list[dict]) -> dict:
        """The dry-run blast-radius over ``surfaces`` (counts only, no write)."""
        return blast_radius(self.propose_many(surfaces))
