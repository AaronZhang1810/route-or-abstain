# Security policy

## Supported version

Only the current `main` branch of this portfolio project is supported.
Historical snapshots, local datasets, serialized policies, and generated
experiment artifacts do not receive security updates.

## Reporting a vulnerability

Use GitHub's private vulnerability-reporting feature when it is enabled for the
repository. If it is unavailable, contact the maintainer through the private
contact method on their GitHub profile. Do not publish credentials, personal
data, exploit details, or unpatched vulnerabilities in a public issue.

Please include the affected revision, reproduction steps, expected impact, and
any suggested mitigation. Use synthetic examples rather than confidential data.

## Trust and deployment boundary

The public interface is a static aggregate report deployed from `docs/`. The
reference experiment is a local batch process; it does not expose an HTTP
service or accept confidential prompts.

Downloaded benchmark rows and policy outputs are untrusted inputs. They must be
handled as data, escaped before HTML rendering, and never evaluated as Python or
shell code. This project predicts which offered BFCL function schema applies;
it does not import or execute the benchmark's described functions.

The reference benchmark requires no API credentials. Keep serialized policies,
row-level predictions, and raw benchmark rows out of version control. The local
artifact loader refuses oversized, structurally invalid, non-finite, or
hash-mismatched model archives; still treat artifacts from other people as
untrusted and regenerate them from verified data when possible.

Before publishing a revision, run `python public_release.py --check` and, after
staging, `python public_release.py --check --staged --history`. The latter audits
the exact Git-index content proposed for the next commit plus every reachable
commit.
