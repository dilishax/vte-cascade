# Anonymous Review Export

This repository includes a deterministic packager (`scripts/build_release.py`) that builds a single-commit anonymized repository for double-blind review without modifying committed files in the main repository.

## Building the Export

```bash
VTE_LEAK_TERMS="term1,term2" .venv/bin/python scripts/build_release.py --skip-runs-tar
```

Pass any identifying strings via `VTE_LEAK_TERMS` or `--extra-leak-terms` so they are never committed to source files. Omit `--skip-runs-tar` when disk space permits to also produce `export/vte_cascade_runs.tar.gz`.

What `scripts/build_release.py` does:
- Exports `git archive HEAD` into `release/vte-cascade/` and creates a single-commit git repository in `export/vte-cascade/` (`branch: main`, placeholder author `AUTHOR NAME <author@example.com>`, fixed UTC timestamp, no git remote).
- Removes identifying frozen specifications from the export copy (`preregistration/v7/SPEC.md`, `preregistration/v8_1/SPEC.md`, and `docs/study4/SPEC.md` if present) and records their exact SHA-256 digests in `preregistration/WITHHELD.md`.
- Replaces local workstation paths inside exported text/JSON files with neutral placeholders (`<REPO_ROOT>`, `<PRIOR_REPO>`, `<STUDY4_REPO>`, `<WORKSPACE>`, `<HOME>`) solely inside the export copy, logging original vs. sanitized SHA-256 digests in `preregistration/WITHHELD.md`.
- Runs an automated leak scan (`--check-leaks`, enabled by default) across every non-binary file in `export/vte-cascade/` for workstation paths, API key prefixes, and any `VTE_LEAK_TERMS` / `--extra-leak-terms`, failing with exact `file:line` matches on any hit.

## Sharing via `anonymous.4open.science`

1. Verify `export/vte-cascade/` passes the built-in leak check and has a single commit:
   ```bash
   git -C export/vte-cascade log --stat -1
   ```
2. Push `export/vte-cascade/` to a dedicated anonymous GitHub repository.
3. Create a read-only anonymized link at <https://anonymous.4open.science> pointing to that repository URL.

## Saved Run Outputs Archive

Because `runs/` exceeds GitHub's 100 MiB file limit, it is gitignored and distributed separately as `vte_cascade_runs.tar.gz` (omitting derived `study3/local/groundtruth.pkl`, which `vte study3 rebuild-groundtruth` regenerates on CPU in ~2 minutes). Reviewers unpack it into `runs/` to run Tier 2 reproduction ([REPRODUCE.md](REPRODUCE.md)).

## Entry Points

- [README.md](README.md): Package overview, 3-command quickstart, and CLI summary.
- [REPRODUCE.md](REPRODUCE.md): Tier 1 (fast CPU check), Tier 2 (full offline replay), Tier 3 (from scratch), and cryptographic verification.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Package layout, logging design, and metric implementations.
