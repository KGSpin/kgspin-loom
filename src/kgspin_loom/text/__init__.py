"""Generic text utilities — pure, dependency-free span helpers.

This package holds domain- and network-free text helpers used across the
loom join-execution surface. Nothing here may import a data-source plugin or
touch the network (loom owns join/stitch only; data pulls live in external
landers).
"""

from kgspin_loom.text.spans import span_nlp_metadata

__all__ = ["span_nlp_metadata"]
