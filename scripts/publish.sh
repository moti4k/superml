#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GENERATED_FILES=(
  "agents/AGENTS.md"
  "README.md"
  ".cursor-plugin/plugin.json"
)

file_sig() {
  local path="$1"
  if [[ -f "$path" ]]; then
    git hash-object --no-filters "$path" | awk '{print $1}'
  else
    echo "__MISSING__"
  fi
}

run_generate() {
  python3 scripts/generate_agents.py
  python3 scripts/generate_cursor_plugin.py
}

run_check() {
  local before=()
  local index
  local changed=()

  for path in "${GENERATED_FILES[@]}"; do
    before+=("$(file_sig "$path")")
  done

  run_generate

  for index in "${!GENERATED_FILES[@]}"; do
    path="${GENERATED_FILES[$index]}"
    if [[ "${before[$index]}" != "$(file_sig "$path")" ]]; then
      changed+=("$path")
    fi
  done

  if [[ ${#changed[@]} -gt 0 ]]; then
    echo "Generated artifacts are outdated."
    echo "Run: ./scripts/publish.sh"
    echo
    echo "Changed files:"
    for path in "${changed[@]}"; do
      echo "$path"
    done
    exit 1
  fi

  # Extra explicit check for cursor-only artifacts
  python3 scripts/generate_cursor_plugin.py --check

  echo "All generated artifacts are up to date."
}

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
  - agents/AGENTS.md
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
