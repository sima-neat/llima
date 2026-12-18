#!/usr/bin/env bash
# Code Hygiene: runtime include boundaries, clang-format and clang-tidy on first-party C++
# (runtime/, tests/). Exits non-zero on any finding.
#
# Runs in the Palette SDK container with clang-format-18, clang-tidy-18 and libomp-18-dev.
# clang-tidy reads the compile database of an SDK configure:
#   ./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
set -euo pipefail
shopt -s inherit_errexit

TOOL_MAJOR=18
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${LLIMA_DEB_BUILD_DIR:-${ROOT}/build-deb}"
TIDY_DIR="${BUILD_DIR}/code-hygiene"
# Changes to these can create findings in unchanged files, so they widen a check to all files.
STYLE_INPUTS=(.clang-format .clang-format-ignore .clang-tidy tools/ci/run_code_hygiene.sh
  tools/ci/clang_compile_db.py)

usage() {
  cat <<EOF
Usage: $(basename "$0") --all
       $(basename "$0") --changed-only [--base <ref>]
       $(basename "$0") --files <list>

  --all           Check every first-party C++ file.
  --changed-only  Check files changed since the merge base with <ref> (default origin/develop),
                  including uncommitted and untracked ones.
  --files <list>  Check the repository-relative paths listed in <list>, one per line, as
                  changed files (for a checkout without .git, as in CI).
EOF
}

MODE=""
BASE="origin/develop"
LIST=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) MODE=all; shift ;;
    --changed-only) MODE=changed; shift ;;
    --base) BASE="${2:?--base needs a ref}"; shift 2 ;;
    --files) MODE=files; LIST="$(realpath -e -- "${2:?--files needs a file}")"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
if [[ -z "${MODE}" ]]; then
  usage >&2
  exit 2
fi
cd "${ROOT}"

# lines <array> <text>: the non-empty lines of <text> into the named array.
lines() {
  local -n out="$1"
  local line
  out=()
  while IFS= read -r line; do
    if [[ -n "${line}" ]]; then
      out+=("${line}")
    fi
  done <<< "$2"
}

require_tool() {
  local tool="$1" version
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "Missing ${tool}: install clang-format-${TOOL_MAJOR}, clang-tidy-${TOOL_MAJOR} and" \
      "libomp-${TOOL_MAJOR}-dev." >&2
    exit 1
  fi
  version="$("${tool}" --version)"
  if [[ ! "${version}" =~ version\ ${TOOL_MAJOR}\. ]]; then
    echo "${tool} must be version ${TOOL_MAJOR}: ${version}" >&2
    exit 1
  fi
}

is_cpp() {
  case "$1" in
    runtime/*.cpp|runtime/*.cc|runtime/*.hpp|runtime/*.h) return 0 ;;
    tests/*.cpp|tests/*.cc|tests/*.hpp|tests/*.h) return 0 ;;
    *) return 1 ;;
  esac
}

is_source() {
  case "$1" in
    *.cpp|*.cc) return 0 ;;
    *) return 1 ;;
  esac
}

all_cpp_files() {
  find runtime tests -type f \( -name '*.cpp' -o -name '*.cc' -o -name '*.hpp' -o -name '*.h' \) |
    sort
}

changed_files() {
  if [[ "${MODE}" == files ]]; then
    cat "${LIST}"
    return
  fi
  local base
  base="$(git merge-base "${BASE}" HEAD)"
  git diff --name-only --diff-filter=d "${base}"
  git ls-files --others --exclude-standard
}

FILES=()
if [[ "${MODE}" != all ]]; then
  listing="$(changed_files | sort -u)"
  lines candidates "${listing}"
  for path in "${candidates[@]}"; do
    for input in "${STYLE_INPUTS[@]}"; do
      if [[ "${path}" == "${input}" ]]; then
        echo "[code-hygiene] ${path} changed; checking all files"
        MODE=all
      fi
    done
    if [[ -f "${path}" ]] && is_cpp "${path}"; then
      FILES+=("${path}")
    fi
  done
fi
if [[ "${MODE}" == all ]]; then
  listing="$(all_cpp_files)"
  lines FILES "${listing}"
fi

# clang-tidy checks a header's names through the sources that include it, so a header to check
# means checking every source.
TIDY_FILES=("${FILES[@]}")
for path in "${FILES[@]}"; do
  if ! is_source "${path}"; then
    listing="$(all_cpp_files)"
    lines TIDY_FILES "${listing}"
    break
  fi
done
SOURCES=()
for path in "${TIDY_FILES[@]}"; do
  if is_source "${path}"; then
    SOURCES+=("${path}")
  fi
done

FAILED=()

echo "[code-hygiene] checking runtime include boundaries"
python3 tools/ci/check_runtime_includes.py || FAILED+=(includes)

echo "[code-hygiene] checking formatting of ${#FILES[@]} file(s)"
if [[ "${#FILES[@]}" -gt 0 ]]; then
  require_tool "clang-format-${TOOL_MAJOR}"
  if ! "clang-format-${TOOL_MAJOR}" --dry-run --Werror --ferror-limit=1 "${FILES[@]}"; then
    echo "[code-hygiene] run clang-format-${TOOL_MAJOR} -i on the files above" >&2
    FAILED+=(format)
  fi
fi

echo "[code-hygiene] checking names in ${#SOURCES[@]} source file(s) with clang-tidy"
if [[ "${#SOURCES[@]}" -gt 0 ]]; then
  require_tool "clang-tidy-${TOOL_MAJOR}"
  if ! command -v "run-clang-tidy-${TOOL_MAJOR}" >/dev/null 2>&1; then
    echo "Missing run-clang-tidy-${TOOL_MAJOR}: install clang-tidy-${TOOL_MAJOR}." >&2
    exit 1
  fi
  if [[ ! -f "${BUILD_DIR}/compile_commands.json" ]]; then
    echo "Missing ${BUILD_DIR}/compile_commands.json; configure first:" >&2
    echo "  ./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON" >&2
    exit 1
  fi
  python3 tools/ci/clang_compile_db.py "${BUILD_DIR}/compile_commands.json" \
    "${TIDY_DIR}/compile_commands.json" "${SOURCES[@]}"
  if ! "run-clang-tidy-${TOOL_MAJOR}" -p "${TIDY_DIR}" \
      -clang-tidy-binary "$(command -v "clang-tidy-${TOOL_MAJOR}")" -quiet; then
    FAILED+=(clang-tidy)
  fi
fi

if [[ "${#FAILED[@]}" -gt 0 ]]; then
  echo "[code-hygiene] FAILED: ${FAILED[*]}" >&2
  exit 1
fi
echo "[code-hygiene] OK"
