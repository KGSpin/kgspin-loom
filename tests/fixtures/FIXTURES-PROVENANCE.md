# Test-fixture provenance

Where every file under `tests/fixtures/` came from. All of them are synthetic or
hand-written; none is copied from a third-party dataset.

**Rule:** a fixture that is not obviously synthetic does not land without a row in
the table below. If you cannot state where it came from and on what terms,
generate a synthetic replacement instead.

| file | what |
|---|---|
| `synthetic_master_data.json` | Fully invented master rows, deliberately DISJOINT from any real registry. Its own `note` field states this: validating snapping on disjoint data proves the logic rather than memorized real keys. |
| `er_ambiguous_pairs.json` | Hand-authored adversarial name-variant groups for the pairwise merge-precision audit. The company names and identifiers used as sample values are public facts; the distractors are invented soundalikes. |
| `normalization_policy.fixture.json` | An injected suffix-tier policy: caller config, not data. |
| `type_compatibility.fixture.yaml` | An injected surface-type to master-type policy: caller config, not data. |
| `join_specs/ai_rd_lens.yaml` | A hand-authored join spec exercising the contract. |

`tests/` is a documented excluded root of the domain-agnostic audit
(`tests/test_domain_agnostic_audit.py::EXCLUDED_ROOTS`): fixtures are the caller
side of the injection contract, so naming domain instances belongs here. No token
from these files may appear in `src/`.
