# Two small OpenCode checks

We used OpenCode 1.19.6 in a disposable directory with a separate home and caches. No repository checkout, private messages or user accounts are needed. The provider points to the authenticated Strata endpoint on 127.0.0.1. OpenCode may fetch its provider dependencies on the first run. Account for that separately if you time a run.

With a fresh Glimmer server running, export the same `STRATA_API_KEY` in the client shell. From this directory use Bash and an installed OpenCode binary. The shell function below creates a fresh work directory on each invocation. The two configurations allow only a read of the synthetic manifest or reading and editing the single Python file. Keep all other agents and plugins disabled.

```bash
fixtures=$PWD
client=$(command -v opencode)
lab=$(mktemp -d)
mkdir "$lab/home"
glimmer_exercise() {
    local task=$1 work label
    work=$(mktemp -d "$lab/work.XXXXXXXX")
    case "$task" in
      read) cp "$fixtures/ticket.json" "$work/"
            label='Synthetic reading exercise' ;;
      edit) cp "$fixtures/inventory.py.txt" "$work/inventory.py"
            label='Synthetic edition inventory fix' ;;
      *) return 2 ;;
    esac
    echo "Inspect $work when the client exits."
    (
      cd "$work" || exit 1
      env -i HOME="$lab/home" PATH=/usr/bin:/bin LANG=C.UTF-8 TERM=xterm-256color \
        XDG_CACHE_HOME="$lab/home/.cache" XDG_DATA_HOME="$lab/home/.local/share" \
        XDG_STATE_HOME="$lab/home/.local/state" XDG_CONFIG_HOME="$lab/home/.config" \
        OPENCODE_CONFIG="$fixtures/$task.json" OPENCODE_DISABLE_MODELS_FETCH=true \
        OPENCODE_DISABLE_EXPERIMENTAL_BETAS=true OPENCODE_DISABLE_AUTOUPDATE=true \
        OPENCODE_DISABLE_DEFAULT_PLUGINS=true OPENCODE_DISABLE_SHARE=true \
        OPENCODE_DISABLE_LSP_DOWNLOAD=true OPENCODE_DISABLE_CLAUDE_CODE=true \
        OPENCODE_DISABLE_PROJECT_CONFIG=true OPENCODE_DISABLE_GIT_SNAPSHOT=true \
        NO_PROXY=127.0.0.1,localhost STRATA_TEST_KEY="${STRATA_API_KEY:?}" \
        "$client" run --pure --format json --model strata-lab/muse-glimmer-1.5-30b-int4 \
        --title "$label" "$(cat "$fixtures/$task.txt")"
    )
}
glimmer_exercise read
glimmer_exercise edit
```

For the read exercise, check for one completed `read` against `ticket.json`, the answer `17-QK-9651-T 21` and a normal stop. Change the inventory code between trials to make sure the client reads the current file.

For the edit exercise, inspect the tool events and diff before testing the file in isolation. Each of the eight cases in `cases.json` requires the exact integer result and unchanged input. Also check the original function signature and docstring. The starting implementation scores 3/8. A single correct edit is evidence of a working tool path. It says very little about larger coding tasks.
