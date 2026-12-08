"""Declared commands of kgspin-loom.

Every way a person or another process is meant to *run* loom is one of the
commands in ``pyproject.toml [project.scripts]``; each points at a ``main`` in
this package. One command per job, variants are subcommands:

* ``kgspin-loom-graph``        → :mod:`kgspin_loom.cli.graph`        (data-flow graph governance)
* ``kgspin-loom-entry-points`` → :mod:`kgspin_loom.cli.entry_points` (``docs/ENTRY-POINTS.md``)

The commands are thin: they parse arguments and run the **existing** scripts
unchanged, by path, from the repo root (so they need a source checkout).
Importing loom as a library goes through :mod:`kgspin_loom.sdk`, not through a
command.
"""
