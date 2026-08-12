# Suggested repository metadata

- **Repository name:** `small-model-tool-use-lab`
- **Description:** Schema-conditioned tool routing and abstention on a pinned BFCL V4 subset, with supervised conditional MLE, guarded preference refinement, and leakage-aware evaluation.
- **Visibility:** Public
- **Topics:** `tool-use`, `function-calling`, `tool-routing`, `conditional-logit`, `supervised-learning`, `preference-learning`, `bfcl`, `statistics`, `offline-evaluation`, `numpy`, `python`

When the repository is ready for a public report, enable GitHub Pages with **GitHub Actions** as the source and create the repository variable `ENABLE_GITHUB_PAGES=true`. Until then, the Pages workflow is intentionally skipped so a private-first push remains green. The workflow publishes only the reviewed `docs/` directory. Raw benchmark rows, row-level predictions, and serialized policies are excluded from both Git and the Pages deployment artifact.

Recommended repository settings:

- require the `Public-release boundary`, `Dependency audit · OSV`, `unittest`, and `Ruff and pytest` checks before merging to `main`;
- enable private vulnerability reporting and Dependabot security updates;
- enable secret scanning and push protection where available; and
- do not attach local data, row-level predictions, or serialized policies to a GitHub release.

The original project code and documentation are MIT-licensed by Jihuan Aaron Zhang. BFCL/Gorilla data remain a separately acquired Apache-2.0 work and are not included in this repository.
