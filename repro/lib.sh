# sourced by repro/<method>/setup.sh

# clone_pinned <url> <dir> [commit]
clone_pinned() {
  local url=$1 dir=$2 commit=${3:-}
  [ -d "$dir/.git" ] || git clone "$url" "$dir"
  if [ -n "$commit" ]; then
    git -C "$dir" fetch --all --quiet
    git -C "$dir" checkout --quiet "$commit"
  fi
  git -C "$dir" rev-parse HEAD > "$dir.commit"
}

# git-lfs pointer files start with this line instead of the real content
ensure_lfs() {
  local repo=$1 file=$2
  if head -c 64 "$repo/$file" | grep -q "git-lfs"; then
    git -C "$repo" lfs install --local --force >/dev/null
    git -C "$repo" lfs pull --include "$file"
  fi
}

# fail early if the active python lacks a module (nothing is installed)
require_modules() {
  "${PYTHON:-python}" -c "import importlib.util, sys
sys.path.insert(0, '../..')
missing = [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]
print('python:', sys.executable)
sys.exit('missing in this environment: ' + ', '.join(missing) if missing else 0)" "$@"
}

# make_orig_venv <pip specs...>: with REPRO_PIN=1, build ./orig_venv with the original's pinned versions
# (needs network); run.sh then runs the original side with orig_venv/bin/python. Without REPRO_PIN, a no-op.
make_orig_venv() {
  [ "${REPRO_PIN:-0}" = 1 ] || return 0
  [ -x orig_venv/bin/python ] || "${PYTHON:-python}" -m venv orig_venv
  orig_venv/bin/python -m pip install --quiet "$@"
}

# python for the original side: orig_venv if it was built, else the active one
orig_python() {
  if [ -x orig_venv/bin/python ]; then echo "$PWD/orig_venv/bin/python"; else echo "${PYTHON:-python}"; fi
}
