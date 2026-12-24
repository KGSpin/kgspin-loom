# Changelog

All notable changes to this project are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

### Fixed

- `PartitionSpec.column` must be a bare identifier (letters, digits, `_`), refused with `ValueError` when it is not.
  The column is put into queries as an identifier; one of the two readers that do so checked it, the other did not.
- An edge record that names no `doc_id` takes the id of the source it was added under, so every joined edge names its
  document. The README quickstart printed `doc_ids: [""]`; it now prints the two source ids.
- The provenance gate refuses a bundle for which no content hash is claimed (`PROVENANCE_HASH_MISSING`). It used to
  approve such a bundle on its name alone, without checking it against the registry.
- A node folded by an earlier pass keeps every source node it already held in `merge_lineage` when a later pass
  folds it again. The later pass used to record only the folded node's own id.

### Added

- A CI workflow runs the tests on every push to `main` and every pull request.
- An `extract_document` source reads the engine's hand-over document directly: entities, relationships and, for each
  stating sentence, what the record says about it (spans, dates, fields, formations), kept as given.
- `fold_name_forms` folds nodes of the named types whose names differ only by a trailing entity form, using the
  caller's normalization policy and no master list. An empty policy, or a type not named, changes nothing.

## 0.1.1 — 2026-12-12

### Changed

- Published on PyPI: install with `pip install kgspin-loom`. Its dependency
  `kgspin-interface` now installs from PyPI too, so a source checkout is no
  longer required to use the library.
- README, CONTRIBUTING and SECURITY updated for installation from PyPI; the
  README is the PyPI project page.
- Project URLs (source, changelog, issues) added to the package metadata.

### Added

- Release workflow: a `v*` tag builds the sdist and wheel, checks them with
  `twine check --strict`, runs the test suite, uploads to TestPyPI and then,
  after manual approval, to PyPI, using trusted publishing.

No change to the library code or its behaviour.

## 0.1.0 — first public release

- Initial public release, installed from source.
