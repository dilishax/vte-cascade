# Provenance of this working copy

| item | value |
|---|---|
| new folder | `/home/dili/Desktop/FINAL_CHANCE/vte-cascade-advisor-revision` |
| source folder (read only) | `/home/dili/Desktop/FINAL_CHANCE/vte-cascade-unified` |
| source commit | `bc645e80e822735ebc39728cf54db7f997ef4f61` (`bc645e8`, 2026-11-18) |
| clone command | `git clone --no-hardlinks --no-local <source> <dst>` |
| git objects | independent (no `.git/objects/info/alternates`, no worktree link, no shared storage) |
| `origin` remote | removed right after cloning (no remote, nothing can be pushed) |
| `runs/`, `data/` | independent `cp -a` copies of the source (gitignored, not part of the clone) |
| source status at clone time | clean (`git status --porcelain` empty) |
| venv | `.venv`, Python 3.11.15 (uv), the pinned analysis requirements + `transformers==4.51.3` (for the UAD inspection) + `torch` (CPU) and `psutil` (the legacy data tests need them) |

The source tree is never written to. Every run of the new code writes only inside this
folder.

## Two files of the copy that grow, and why

`runs/study2/test_loads.log` and `runs/study3/test_loads.log` are the register of the
TEST reads of the original runs. When the analyses of the three studies are re-run against
the copy (the equivalence test does exactly that), the loader appends its own TEST reads
to the log of the run folder it reads. That is the registered behaviour of the original
code, and it happens **in the copy**, never in the source.

The new revision's own TEST reads are logged separately, in
`runs/advisor-revision/test_loads.log`, so that the copied logs keep the record of the
original runs.

## The final check

At the end of the work the source was checked again: `git rev-parse HEAD` is still
`bc645e80e822735ebc39728cf54db7f997ef4f61` and `git status --porcelain` is empty, and the
SHA-256 of every file of the source's `runs/` and `data/` is equal to the SHA-256 of the
copy in this folder (except the two log files above, which the re-run analyses append to
in the copy only).
