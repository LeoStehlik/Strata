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
base=skeptikal-strata-v0.2.33-gfx1151
python3 tools/settings_register.py --check
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
for name in qwen4-q8-bf16 flash-next-t2; do
    src=tools/tiercel/release
    # R2 changes Qwen4 only. Reproduce the original v0.2.33 Flash-Next archive
    # from its pinned distribution files so existing installations need no update.
    pkg="$base-r2-$name"
    distribution=()
    if [[ $name == flash-next-t2 ]]; then
        pkg="$base-$name"
        previous=c40f3a3cb7108eceb4e03d9015995f737737f17a
        distribution=("$previous")
        mkdir -p "$work/v1"
        git archive "$previous" "$src" docs/SKEPTIKAL_TECHIE.md | tar -xf - -C "$work/v1"
        cmp "$src/$name.json" "$work/v1/$src/$name.json"
        src="$work/v1/$src"
    fi
    dir="$work/$pkg"
    mkdir -p "$dir/bin"
    install -m 0644 "$src/$name.json" "$dir/BUILD.json"
    install -m 0755 "$src/start.py" "$dir/"
    if [[ $name == flash-next-t2 ]]; then
        install -m 0644 "$work/v1/docs/SKEPTIKAL_TECHIE.md" "$dir/README.md"
    else
        install -m 0644 docs/SKEPTIKAL_TECHIE.md "$dir/README.md"
        install -m 0644 docs/QWEN4_TIERCEL_CACHE.md "$dir/"
        mkdir -p "$dir/tools/tiercel"
        install -m 0644 tools/tiercel/{replay_cache,test_replay_cache}.py "$dir/tools/tiercel/"
    fi
    read -r rev control sha < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["engine_source"],p["control_source"],p["binary_sha256"])' "$dir/BUILD.json")
    # Avoid packaging an unexpected engine or a stale copy of the HTTP layer.
    git diff --exit-code "$rev" "${distribution[@]}" -- engine
    # Later test-only fixes do not alter the pinned runtime.
    git diff --exit-code "$control" "${distribution[@]}" -- LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
        terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
        ':(exclude)terminal/tools/test_*.py'
    binary=$qwen
    if [[ $name == flash-next-t2 ]]; then binary=$flash; fi
    install -m 0755 "$binary" "$dir/bin/strata"
    (cd "$dir" && printf '%s  bin/strata\n' "$sha" | sha256sum --check)
    # Only committed Control files and third-party notices, never an installed runtime or home directory.
    git archive "$control" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
        terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
        'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' | tar --no-same-permissions -xf - -C "$dir"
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
(cd "$out" && printf '%s  %s\n' 5b2b144302af99340e9fe95921f263f36bd9816cc43ecbe56314f0ec9d9fec3a \
    "$base-flash-next-t2.tar.gz" | sha256sum --check)
(cd "$out" && sha256sum "$base-"*.tar.gz > SHA256SUMS && sha256sum --check SHA256SUMS)
