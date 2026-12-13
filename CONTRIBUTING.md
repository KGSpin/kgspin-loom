# Contributing

Thank you for your interest. Bug reports, documentation fixes and pull requests are welcome. For general questions,
write to info@kgspin.pro.

## Code of conduct

This project follows the Contributor Covenant 2.1; see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Licence of contributions

This project is licensed under the Apache License, Version 2.0. By contributing, you agree that your contribution is
licensed under the same licence (Apache-2.0 section 5). There is **no contributor licence agreement (CLA)**.

## Developer Certificate of Origin (DCO)

Every commit must be signed off to certify the Developer Certificate of Origin 1.1
(https://developercertificate.org/). Sign off with:

```bash
git commit -s
```

which adds this line to the commit message, using your real name and an e-mail address you control:

```
Signed-off-by: Your Name <your.email@example.org>
```

Pull requests with unsigned commits cannot be merged. To sign off commits you already made:
`git rebase --signoff <base>`, then force-push your branch.

## Setting up

Clone the repository and install it in editable mode with the test extra: `pip install -e ".[test]"`. Its
dependencies, including `kgspin-interface`, install from PyPI. See the README for details.

## Running the tests

```bash
pytest -q
```

The suite is offline: no database, no network and no model download.

All tests must pass before a pull request is merged. If you change behaviour, add or update a test. If you change
the stitch / assemble / resolve / snap pipeline, regenerate the data-flow graph (`make graph-regen`) and run
`make graph-check`.

## Pull requests

- Keep each pull request to one change, with a short description of what and why.
- Run the linter before pushing: `ruff check .`.
- Do not commit credentials, personal data, model weights, or data you do not have the right to redistribute.

## Reporting security issues

Do not open a public issue. Follow [SECURITY.md](SECURITY.md).
