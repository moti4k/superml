#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GENERATED_FILES=(
  "integrations/GEMINI.md"
  "README.md"
  ".cursor-plugin/plugin.json"
)

run_generate() {
  python3 scripts/generate_agents.py
  python3 scripts/generate_cursor_plugin.py
}

# Render in an isolated copy so --check never rewrites local edits.
run_check() (
  local scratch path changed=0
  scratch=$(mktemp -d)
  trap 'rm -rf -- "$scratch"' EXIT
  mkdir -p "$scratch/scripts"
  cp -R .claude-plugin skills README.md "$scratch/"
  cp scripts/generate_agents.py scripts/generate_cursor_plugin.py scripts/AGENTS_TEMPLATE.md "$scratch/scripts/"
  (cd "$scratch" && run_generate)
  for path in "${GENERATED_FILES[@]}"; do
    if ! cmp -s "$path" "$scratch/$path"; then
      echo "Outdated generated file $path"
      changed=1
    fi
  done
  if [[ "$changed" -ne 0 ]]; then
    echo "Run bash scripts/publish.sh to regenerate."
    exit 1
  fi
  echo "All generated artifacts are up to date."
)

case "${1:-}" in
  "")
    run_generate
    echo "Publish artifacts generated successfully."
    ;;
  "--check")
    run_check
    ;;
  "-h"|"--help")
    cat <<'EOF'
Usage:
  ./scripts/publish.sh         Generate all publish artifacts
  ./scripts/publish.sh --check Verify generated artifacts are up to date

This script regenerates:
  - integrations/GEMINI.md
  - README.md (skills table section)
  - .cursor-plugin/plugin.json
EOF
    ;;
  *)
    echo "Unknown option: $1" >&2
    echo "Use --help for usage." >&2
    exit 2
    ;;
esac
