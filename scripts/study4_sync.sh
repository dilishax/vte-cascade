#!/usr/bin/env bash
# Study 4 laptop <-> rented RTX 3090 server. Run ON THE LAPTOP from the repository root.
#   SRV=user@host PORT=22 bash scripts/study4_sync.sh code     # committed code -> ~/study4/repo (before setup)
#   SRV=user@host PORT=22 bash scripts/study4_sync.sh inputs   # after B1 + B2: manifest + 8 dev-block inputs
#   SRV=user@host PORT=22 bash scripts/study4_sync.sh backup   # during B3: copy partial drafts, no checks
#   SRV=user@host PORT=22 bash scripts/study4_sync.sh pull     # after B3: drafts back + SHA-256 on both sides
# The OpenRouter key and HF token are removed from this script's environment before any ssh/rsync, and
# nothing sent contains an OpenRouter key pattern. B1/B2 input files are never sent.
set -euo pipefail
unset OPENROUTER_API_KEY HF_TOKEN
: "${SRV:?set SRV=user@host}"
PORT="${PORT:-22}"
RUN="runs/study4/gate"
REMOTE="study4/repo" # relative to the server user's home
DEV_BLOCKS=(probe router_train gate unlabeled)
TASKS=(math mmlu_pro)
ssh_() { ssh -p "$PORT" -o 'SendEnv=-*' "$SRV" "$@"; }
rsync_() { rsync -a --info=stats1 -e "ssh -p $PORT -o SendEnv=-*" "$@"; }
die() { printf 'STOP: %s\n' "$*" >&2; exit 1; }
[[ -f src/vte_cascade/study4/local.py ]] || die "run from the repository root"

case "${1:-}" in
code)
    [[ -z "$(git status --porcelain -- src scripts requirements.txt)" ]] || die "commit the code first"
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    git archive HEAD src scripts requirements.txt | tar -x -C "$stage"
    git rev-parse HEAD >"$stage/COMMIT"
    ! grep -rIlq 'sk-or-v[1]' "$stage" || die "staged code contains an OpenRouter key pattern"
    ssh_ "mkdir -p $REMOTE"
    rsync_ --delete --exclude /runs/ "$stage/" "$SRV:$REMOTE/"
    echo "code at commit $(cat "$stage/COMMIT") is on $SRV:~/$REMOTE"
    ;;
inputs)
    files=("$RUN/manifest.json" "$RUN/manifest-lock.json")
    for t in "${TASKS[@]}"; do for b in "${DEV_BLOCKS[@]}"; do files+=("$RUN/inputs/${t}_$b.json"); done; done
    for f in "${files[@]:0:2}"; do # the frozen manifest and its lock (B2 commits them with git add -f)
        git ls-files --error-unmatch "$f" >/dev/null 2>&1 || die "$f is not committed (run B1 + B2 first)"
        git diff --quiet HEAD -- "$f" || die "$f differs from the commit"
    done
    # the input files are not in git: check each against its SHA-256 in the frozen manifest
    PYTHONPATH=src .venv/bin/python -c "
from pathlib import Path
from vte_cascade.study4 import regime
for t in regime.TASKS:
    for b in regime.DEV_BLOCKS:
        regime.load_block(Path('$RUN'), t, b)
print('8 dev-block inputs equal the manifest hashes')" || die "an input file differs from the manifest"
    sha256sum "${files[@]}" >"$RUN/inputs.SHA256SUMS"
    ! grep -Ilq 'sk-or-v[1]' "${files[@]}" || die "an input file contains an OpenRouter key pattern"
    printf '%s\n' "${files[@]}" "$RUN/inputs.SHA256SUMS" | rsync_ --files-from=- ./ "$SRV:$REMOTE/"
    ssh_ "cd $REMOTE && sha256sum -c $RUN/inputs.SHA256SUMS && ! ls $RUN/inputs | grep -E 'b[12]_'"
    echo "laptop inputs.SHA256SUMS: $(sha256sum "$RUN/inputs.SHA256SUMS" | cut -d' ' -f1)"
    echo "manifest + ${#files[@]} files checked on the server; no B1/B2 file there"
    ;;
backup)
    mkdir -p "$RUN/../gate_drafts_backup"
    rsync_ "$SRV:$REMOTE/$RUN/drafts/" "$RUN/../gate_drafts_backup/"
    echo "partial copy in runs/study4/gate_drafts_backup (not checked; the real copy comes from pull)"
    ;;
pull)
    remote_sum=$(ssh_ "cd $REMOTE/$RUN && find drafts -type f ! -name '*.tmp.npz' -print0 | sort -z | xargs -0 sha256sum >drafts.SHA256SUMS && sha256sum drafts.SHA256SUMS" | cut -d' ' -f1)
    echo "server drafts.SHA256SUMS: $remote_sum"
    rsync_ "$SRV:$REMOTE/$RUN/drafts" "$SRV:$REMOTE/$RUN/drafts.SHA256SUMS" "$RUN/"
    local_sum=$(sha256sum "$RUN/drafts.SHA256SUMS" | cut -d' ' -f1)
    [[ "$local_sum" == "$remote_sum" ]] || die "checksum list differs after transfer ($local_sum)"
    (cd "$RUN" && sha256sum --quiet -c drafts.SHA256SUMS) || die "a draft file differs from the server"
    echo "laptop drafts.SHA256SUMS: $local_sum ($(wc -l <"$RUN/drafts.SHA256SUMS") files, all equal)"
    PYTHONPATH=src .venv/bin/python - "$RUN" <<'PY'
import sys
from pathlib import Path
from vte_cascade.study4 import local, regime
run = Path(sys.argv[1])
for task in regime.TASKS:
    for block in local.BLOCKS:
        d = local.load_drafts(run, task, block)  # receipt vs manifest + every checkpoint hash
        receipt = local.read_json(local.block_dir(run, task, block) / "receipt.json")
        assert not receipt["smoke"] and receipt["n"] == len(regime.load_block(run, task, block)), (task, block)
        print(task, block, "n", receipt["n"], "s/q", {k: round(v, 2) for k, v in d["seconds_per_q"].items()})
print("B3 drafts complete and verified")
PY
    ;;
*) die "usage: SRV=user@host [PORT=22] bash scripts/study4_sync.sh {code|inputs|backup|pull}" ;;
esac
