"""Snapping models — candidate, resolution, audit verdict."""

from __future__ import annotations

from kgspin_loom.snapping.models.resolution import (
    AuditResult,
    MasterCandidate,
    Resolution,
    no_snap,
)

__all__ = ["AuditResult", "MasterCandidate", "Resolution", "no_snap"]
