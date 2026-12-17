# Anonymous Review Export

This repository supports both a full archival/public tree and a sanitized single-commit export for double-blind review, generated deterministically by `scripts/build_release.py`.

## What `scripts/build_release.py` Does

Running:

```bash
VTE_LEAK_TERMS="term1,term2" .venv/bin/python scripts/build_release.py --skip-runs-tar
```

(pass any author, advisor, or workstation terms via `VTE_LEAK_TERMS` or `--extra-leak-terms` so they are never committed into repository files; omit `--skip-runs-tar` when disk space permits to also build `export/vte_cascade_runs.tar.gz`) creates:

- `release/vte-cascade/` and `export/vte-cascade/`: a clean single-commit git repository (`branch: main`, placeholder author `AUTHOR NAME <author@example.com>`, fixed UTC timestamp, no git remote).
- **Withheld identifying SPECs (without modifying the source repo)**: Three frozen specification files that identify authors/advisors are removed from the anonymous export copy and replaced by their exact SHA-256 digests in `preregistration/WITHHELD.md`:
  - `preregistration/v7/SPEC.md` (Study 1 round 1)
  - `preregistration/v8_1/SPEC.md` (Study 1 round 2 & Study 2)
  - `docs/study4/SPEC.md` (Study 4; line 3 names the thesis advisor)
- **Anonymous-export-only machine-path sanitization**: Local workstation home and desktop paths recorded inside historical logs/JSONs/reports are replaced with neutral placeholders (`<REPO_ROOT>`, `<PRIOR_REPO>`, `<STUDY4_REPO>`, `<WORKSPACE>`, `<HOME>`) **only inside the exported copy** (original frozen files in the main repository remain byte-for-byte untouched), with original vs. sanitized SHA-256 digests logged in `preregistration/WITHHELD.md`.
- **Automated leak check (`--check-leaks`, enabled by default)**: Scans every non-binary file in `export/vte-cascade/` for generic workstation paths, API key prefixes, and any runtime `--extra-leak-terms` / `VTE_LEAK_TERMS`, failing with exact `file:line` matches on any hit.

## Sharing via `anonymous.4open.science`

1. Verify `export/vte-cascade/` passes the built-in leak check and has a single commit:
   ```bash
   git -C export/vte-cascade log --stat -1
   ```
2. Push `export/vte-cascade/` to a dedicated anonymous GitHub repository (using a non-identifying account).
3. Create a read-only anonymized link at <https://anonymous.4open.science> pointing to that repository URL and include the anonymized link in the submission.

## Saved Run Outputs Archive

Because `runs/` exceeds GitHub's 100 MiB file limit, it is gitignored and distributed separately as `vte_cascade_runs.tar.gz` (omitting derived `study3/local/groundtruth.pkl`, which `vte study3 rebuild-groundtruth` regenerates on CPU in ~2 minutes). Reviewers unpack it into `runs/` to run Tier 2 reproduction ([REPRODUCE.md](REPRODUCE.md)).

## Reviewer Entry Points

- [README.md](README.md): Empirical program summary, 3-command quickstart, and CLI overview.
- [REPRODUCE.md](REPRODUCE.md): Tier 1 (2 min CPU), Tier 2 (full offline replay), and Tier 3 (from scratch).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Codebase architecture, logging design, and guards.
- [docs/HISTORY.md](docs/HISTORY.md): Studies, working labels, hashes, and timestamps.
- [docs/INTEGRITY.md](docs/INTEGRITY.md): Lock chains, OpenTimestamps verification, and untouched `B1`/`B2` confirmation blocks.
