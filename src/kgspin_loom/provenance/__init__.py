"""Provenance — join-spec comparability gating + the cross-repo evidence contract."""

from kgspin_loom.provenance.contract import (
    PROVENANCE_PHASE_A_FIELDS,
    PROVENANCE_PHASE_B_FIELDS,
    VERIFICATION_STATUS_ENUM,
    is_grounded,
    project_provenance,
    project_source_span,
    validate_provenance,
)
from kgspin_loom.provenance.stitch_provenance import (
    JOIN_SPEC_HASH_ALGORITHM,
    are_comparable,
    join_spec_canonical_dict,
    join_spec_content_hash,
    stitch_provenance,
)

__all__ = [
    "JOIN_SPEC_HASH_ALGORITHM",
    "PROVENANCE_PHASE_A_FIELDS",
    "PROVENANCE_PHASE_B_FIELDS",
    "VERIFICATION_STATUS_ENUM",
    "are_comparable",
    "is_grounded",
    "join_spec_canonical_dict",
    "join_spec_content_hash",
    "project_provenance",
    "project_source_span",
    "stitch_provenance",
    "validate_provenance",
]
