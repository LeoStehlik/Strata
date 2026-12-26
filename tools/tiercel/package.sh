#!/usr/bin/env bash
# Package the two tested engines. Deliberately refuse binaries from other builds.
set -euo pipefail
# Keep permissions deterministic across packaging hosts.
umask 077
if [[ $# != 3 ]]; then
    echo "Usage: $0 QWEN4_EXE FLASH_NEXT_T2_EXE NEW_OUTPUT_DIR" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
qwen=$(realpath -e "$1")
flash=$(realpath -e "$2")
mkdir "$3"
out=$(cd "$3" && pwd)
cd "$root"
base=skeptikal-strata-v0.2.34-gfx1151-r2.2
head=$(git rev-parse HEAD)
git diff --exit-code "$head" -- LICENSE engine terminal tools/tiercel docs
# The only shared-engine change since the Glimmer-only work is the pinned
# Flash-Next DFlash-2 fix. Qwen4 ships its original measured R2 executable.
git diff --exit-code 027fa4393a3d00d089a2e84ecd2ea1702274fc77 483ec223db2e9d01476873f40cd1fb4979241864 -- engine ':(exclude)engine/src/muse_glimmer/**'
git diff --exit-code d643f3e485723edc14c16d8d53af200aedc077af "$head" -- engine
python3 tools/settings_register.py --check
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
for name in qwen4-q8-bf16 flash-next-t2; do
    src=tools/tiercel/release
    pkg="$base-$name"
    dir="$work/$pkg"
    mkdir -p "$dir/bin"
    install -m 0755 "$src/start.py" "$dir/"
    python3 -ISB - "$dir/BUILD.json" "$head" "$name" <<'PYMETA'
from pathlib import Path
import json, sys
root = Path.cwd()
sys.path.insert(0, str(root / "tools/tiercel"))
from maintenance_check import qwen_manifest
meta = qwen_manifest(root, sys.argv[3], sys.argv[2])
Path(sys.argv[1]).write_text(json.dumps(meta, indent=2) + "\n")
PYMETA
    # The source report verifies the archive hashes, so it lives outside
    # the archives. Spell out source-only references for offline readers.
    sed -E -e 's/\[([^]]+)\]\((MUSE_GLIMMER\.md|QWEN_R2\.md)(#[^)]+)?\)/\1 (`docs\/\2` in the source checkout)/g' \
        -e 's@\][(]STRIX_MAINTENANCE.md@](docs/STRIX_MAINTENANCE.md@g' \
        docs/SKEPTIKAL_TECHIE.md >"$dir/README.md"
    install -m 0644 docs/QWEN4_TIERCEL_CACHE.md "$dir/"
    if [[ $name == qwen4-q8-bf16 ]]; then
        mkdir -p "$dir/tools/tiercel"
        install -m 0644 tools/tiercel/{replay_cache,test_replay_cache}.py "$dir/tools/tiercel/"
    fi
    sha=$(python3 -ISB -c 'import json,sys; print(json.load(open(sys.argv[1]))["binary_sha256"])' "$dir/BUILD.json")
    binary=$qwen
    if [[ $name == flash-next-t2 ]]; then binary=$flash; fi
    install -m 0755 "$binary" "$dir/bin/strata"
    (cd "$dir" && printf '%s  bin/strata\n' "$sha" | sha256sum --check)
    # Only committed Control files and third-party notices, never an installed runtime or home directory.
    git archive "$head" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
        terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
        'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' \
        ':(exclude)terminal/data/experimental-speed-projection/*.gguf' \
        tools/tiercel/maintenance_check.py tools/tiercel/api_check.py "$src/$name.json" \
        docs/STRIX_MAINTENANCE.md | tar --no-same-permissions -xf - -C "$dir"
    python3 -ISB "$dir/tools/tiercel/maintenance_check.py" --package --identity-only --expected-source "$head"
    install -m 0644 "$src/liburing-copyright.txt" "$dir/"
    (
        cd "$dir"
        find . -type d -exec chmod 0755 {} +
        find . -type f -exec chmod a+r,u+w,go-w {} +
        find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
        chmod 0644 SHA256SUMS
    )
    tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 \
        -C "$work" -cf - "$pkg" | gzip -n -6 > "$out/$pkg.tar.gz"
done
(cd "$out" && sha256sum "$base-"*.tar.gz > SHA256SUMS && sha256sum --check SHA256SUMS)
