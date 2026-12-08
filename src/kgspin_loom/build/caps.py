"""Builder caps.

Every bound comes from one documented place: loom stands self-contained, so
the class defaults ARE the defaults here. The API ``caps`` payload still wins;
unknown keys and non-int/negative values raise ``ValueError`` so a typo'd cap
never silently becomes an unbounded build.
"""

from __future__ import annotations

_DEFAULT_CAPS = {
    "max_agent_steps": 16,
    "candidate_pool_k": 12,
    "entity_select_k": 5,
    "max_ctgov_queries": 3,
    "max_trials_per_query": 2,
    "max_news_queries": 3,
    "max_on_demand_extractions": 4,
    "token_budget": 20_000,
    "hops": 2,
}


def default_caps() -> dict[str, int]:
    return dict(_DEFAULT_CAPS)


def resolve_caps(overrides: dict | None = None) -> dict[str, int]:
    """Config defaults merged with the ``caps`` payload (payload wins)."""
    caps = default_caps()
    for key, value in (overrides or {}).items():
        if key not in caps:
            raise ValueError(f"unknown cap {key!r}; valid caps: {sorted(caps)}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"cap {key!r} must be a non-negative integer, got {value!r}")
        caps[key] = value
    return caps
