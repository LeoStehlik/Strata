#!/usr/bin/env bash
# Package the two tested engines. Deliberately refuse binaries from other builds.
set -euo pipefail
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
base=skeptikal-strata-v0.2.32-gfx1151
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
for name in qwen4-q8-bf16 flash-next-t2; do
    src=tools/tiercel/release
    dir="$work/$base-$name"
    mkdir -p "$dir/bin"
    install -m 0644 "$src/$name.json" "$dir/BUILD.json"
    read -r rev sha < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["engine_source"],p["binary_sha256"])' "$dir/BUILD.json")
    binary=$qwen
    if [[ $name == flash-next-t2 ]]; then binary=$flash; fi
    install -m 0755 "$binary" "$dir/bin/strata"
    (cd "$dir" && printf '%s  bin/strata\n' "$sha" | sha256sum --check)
    # Only committed Control files and third-party notices, never an installed runtime or home directory.
    git archive "$rev" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
        terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
        'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' | tar -xf - -C "$dir"
    install -m 0644 "$src/liburing-copyright.txt" "$dir/"
    install -m 0755 "$src/start.py" "$dir/"
    install -m 0644 docs/SKEPTIKAL_TECHIE.md "$dir/README.md"
    (
        cd "$dir"
        find . -type d -exec chmod 0755 {} +
        find . -type f -exec chmod a+r,u+w,go-w {} +
        find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
        chmod 0644 SHA256SUMS
    )
    tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 \
        -C "$work" -cf - "$base-$name" | gzip -n -6 > "$out/$base-$name.tar.gz"
done
(cd "$out" && sha256sum "$base-"*.tar.gz > SHA256SUMS && sha256sum --check SHA256SUMS)
