# Security policy

## Reporting a vulnerability

Please report security issues privately to **security@kgspin.pro**. Do not open a public
issue, pull request or discussion for a suspected vulnerability.

Include, where you can:
- the affected repository and the commit hash or tag;
- what the issue is and what an attacker could do with it;
- steps to reproduce, or a proof of concept;
- whether you believe it is already public.

What happens next:
1. We acknowledge your report.
2. We confirm or rule out the issue and tell you which.
3. If confirmed, we prepare a fix, agree a disclosure date with you, and credit you in the release notes unless you
   ask us not to.

Please give us a reasonable chance to fix the issue before you disclose it.

## Supported versions

This project is published on PyPI as `kgspin-loom`; each release is built from a git tag of the form `v<version>`.
Security fixes are made on the latest release only; older releases are not patched.

| version | supported |
|---|---|
| latest release (`v<version>` tag) | yes |
| older releases | no |
| untagged commits | no |

## Trust boundaries

- **Graph store.** loom owns no database and opens no connection. Storage-backed features take a store object the
  calling application supplies; that object, its credentials and its access controls are the application's
  responsibility.
- **Model weights (optional).** The default embedder, `hash_embedder`, is offline and downloads nothing. With the
  `retrieval` extra, passing `embed_fn=real_embedder` downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging
  Face on first use. The weights are not verified against a
  hash and the revision is not pinned. In restricted environments, pre-download and review the weights, or inject
  your own embedder.

## Scope

In scope: the code in this repository at a supported tag. Out of scope: third-party models and data, the graph
store you connect, and vulnerabilities in dependencies that are already reported upstream (report those upstream;
tell us if our pinned version is affected).
