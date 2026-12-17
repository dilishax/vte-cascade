# Anonymous review

This repository is prepared for double-blind review. `LICENSE`, `CITATION.cff` and `README.md` hold placeholders
instead of author names; the names, the affiliation and the paper title are added only after acceptance. The commit
identity is a placeholder too (`AUTHOR NAME <author@example.com>`). Two specification files are withheld until after
review; their SHA-256 values are in `preregistration/WITHHELD.md`.

## Sharing it through anonymous.4open.science

The service shows an anonymized, read-only copy of a GitHub repository; its page asks for the repository URL
(project page: <https://github.com/tdurieux/anonymous_github>, checked 2026-11-17). Uploading a local folder is not
described there. Steps:

1. Push this folder, with its single commit, to a new GitHub repository under an account that does not identify the
   authors.
2. Open <https://anonymous.4open.science>, paste the repository URL, add any terms that must be hidden, and create
   the anonymized link.
3. Put the anonymized link, not the GitHub URL, into the submission.

## The saved run outputs

The analyses read the saved outputs in `vte_cascade_runs.tar.gz` (about 160 MB; unpack it into `runs/`, which then
holds `study1/`, `study2/`, `study3/`, `automix/` and `market_map/`; contents in `REPRODUCE.md`). GitHub refuses files
larger than 100 MiB in a repository, so the archive is not part of the git tree. Provide it as supplementary material
of the submission (or attach it to a release of the anonymous repository; whether the anonymized view shows release
files was not checked).

## Where to start

`README.md` (the question, the three studies, the limits), `REPRODUCE.md` (commands), `docs/ARCHITECTURE.md` (the
code), `docs/HISTORY.md` (registration records, dates, hashes, and the working labels used in them).
