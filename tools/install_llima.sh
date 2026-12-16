#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
INSTALL_MANIFEST="${LLIMA_INSTALL_MANIFEST:-llima-install-manifest.txt}"
LLIMA_PACKAGE_MANIFEST="${LLIMA_PACKAGE_MANIFEST:-llima-package-manifest.json}"
LLIMA_BUILDINFO_FILE="${LLIMA_BUILDINFO_FILE:-/etc/buildinfo}"
ELXR_SDK_RELEASE_FILE="${ELXR_SDK_RELEASE_FILE:-/etc/sdk-release}"
LLIMA_INSTALLER_SKIP_PLATFORM_CHECK="${LLIMA_INSTALLER_SKIP_PLATFORM_CHECK:-OFF}"
LLIMA_INSTALLER_RUNTIME_ONLY="${LLIMA_INSTALLER_RUNTIME_ONLY:-OFF}"
SUDO_PASSWORD="${SUDO_PASSWORD:-${DEVKIT_PASSWORD:-}}"
DEFAULT_SUDO_PASSWORD="${DEFAULT_SUDO_PASSWORD:-edgeai}"

log() {
  printf '[install_llima] %s\n' "$*"
}

resolve_package_manifest_path() {
  if [[ "${LLIMA_PACKAGE_MANIFEST}" == /* ]]; then
    printf '%s\n' "${LLIMA_PACKAGE_MANIFEST}"
    return 0
  fi
  printf '%s\n' "${SCRIPT_DIR}/${LLIMA_PACKAGE_MANIFEST}"
}

read_manifest_platform_version() {
  local manifest_path="$1"
  python3 - "${manifest_path}" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
try:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
except FileNotFoundError:
    raise SystemExit(f"missing package manifest: {manifest_path}")
except json.JSONDecodeError as exc:
    raise SystemExit(f"invalid package manifest JSON: {manifest_path}: {exc}")

version = str(data.get("platform-version", "")).strip()
if not version:
    raise SystemExit(f"missing or empty platform-version in package manifest: {manifest_path}")
print(version.split("+", 1)[0])
PY
}

read_devkit_platform_version() {
  local buildinfo_file="$1"
  awk -F'=' '
    $1 ~ /^[[:space:]]*DISTRO_VERSION[[:space:]]*$/ {
      value=$2
      sub(/^[[:space:]]+/, "", value)
      sub(/[[:space:]]+$/, "", value)
      print value
      exit
    }
  ' "${buildinfo_file}" 2>/dev/null || true
}

ensure_platform_compatible() {
  if [[ "${LLIMA_INSTALLER_SKIP_PLATFORM_CHECK}" == "ON" ]]; then
    log "LLIMA_INSTALLER_SKIP_PLATFORM_CHECK=ON; skipping platform compatibility check."
    return 0
  fi
  if [[ -f "${ELXR_SDK_RELEASE_FILE}" ]]; then
    echo "The root LLiMa artifact installs a Modalix DevKit; it must not be run in an eLxr SDK container." >&2
    exit 1
  fi
  if [[ "$(dpkg --print-architecture)" != "arm64" ]]; then
    echo "The root LLiMa artifact requires an arm64 Modalix DevKit." >&2
    exit 1
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 is required to read the LLiMa package manifest before install." >&2
    exit 1
  fi

  local manifest_path expected actual
  manifest_path="$(resolve_package_manifest_path)"
  if ! expected="$(read_manifest_platform_version "${manifest_path}")"; then
    echo "Unable to verify LLiMa package platform compatibility." >&2
    exit 1
  fi

  if [[ ! -f "${LLIMA_BUILDINFO_FILE}" ]]; then
    echo "Cannot verify Modalix DevKit compatibility: missing ${LLIMA_BUILDINFO_FILE}." >&2
    echo "This installer only supports Modalix DevKit targets." >&2
    exit 1
  fi
  if ! grep -qE '^MACHINE[[:space:]]*=[[:space:]]*modalix' "${LLIMA_BUILDINFO_FILE}"; then
    echo "Cannot verify Modalix DevKit compatibility: ${LLIMA_BUILDINFO_FILE} does not report MACHINE=modalix." >&2
    exit 1
  fi

  actual="$(read_devkit_platform_version "${LLIMA_BUILDINFO_FILE}")"
  if [[ -z "${actual}" ]]; then
    echo "Cannot verify platform compatibility: DISTRO_VERSION is missing in ${LLIMA_BUILDINFO_FILE}." >&2
    exit 1
  fi
  if [[ "${actual}" != "${expected}" ]]; then
    echo "Incompatible platform version for this LLiMa package." >&2
    echo "  Package platform-version: ${expected} (${manifest_path})" >&2
    echo "  Detected DISTRO_VERSION: ${actual} (${LLIMA_BUILDINFO_FILE})" >&2
    echo "Refusing to install before modifying apt packages." >&2
    exit 1
  fi

  log "Platform compatibility verified: ${actual}"
}

run_sudo() {
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
    return
  fi
  if ! command -v sudo >/dev/null 2>&1; then
    echo "sudo is required to install LLiMa packages." >&2
    exit 1
  fi
  if sudo -n true >/dev/null 2>&1; then
    sudo "$@"
    return
  fi

  local password="${SUDO_PASSWORD:-${DEFAULT_SUDO_PASSWORD}}"
  if printf '%s\n' "${password}" | sudo -S -v >/dev/null 2>&1; then
    printf '%s\n' "${password}" | sudo -S "$@"
    return
  fi

  echo "Unable to authenticate with sudo." >&2
  exit 1
}

for command_name in apt-get dpkg dpkg-deb dpkg-query; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "${command_name} is required to install LLiMa." >&2
    exit 1
  fi
done

ensure_platform_compatible

manifest_path="${SCRIPT_DIR}/${INSTALL_MANIFEST}"
if [[ ! -f "${manifest_path}" ]]; then
  echo "LLiMa install manifest not found: ${manifest_path}" >&2
  exit 1
fi

declare -A seen_files=()
declare -A llima_debs=()
declare -A llima_versions=()
declare -A runner_versions=()
declare -A runner_debs=()
debs=()

while IFS= read -r line || [[ -n "${line}" ]]; do
  line="${line%%#*}"
  line="${line%$'\r'}"
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -n "${line}" ]] || continue
  if [[ "${line}" != "$(basename "${line}")" || "${line}" != *.deb ]]; then
    echo "Invalid entry in ${INSTALL_MANIFEST}: ${line}" >&2
    exit 1
  fi
  if [[ -n "${seen_files["${line}"]+x}" ]]; then
    echo "Duplicate entry in ${INSTALL_MANIFEST}: ${line}" >&2
    exit 1
  fi

  deb_path="${SCRIPT_DIR}/${line}"
  if [[ ! -f "${deb_path}" ]]; then
    echo "Install manifest references a missing package: ${line}" >&2
    exit 1
  fi
  seen_files["${line}"]=1

  package="$(dpkg-deb -f "${deb_path}" Package 2>/dev/null || true)"
  version="$(dpkg-deb -f "${deb_path}" Version 2>/dev/null || true)"
  if [[ -z "${package}" || -z "${version}" ]]; then
    echo "Unable to read package identity from ${line}." >&2
    exit 1
  fi
  case "${package}" in
    sima-lmm-core|sima-lmm-cli|sima-lmm-dev)
      if [[ -n "${llima_debs["${package}"]+x}" ]]; then
        echo "Install bundle contains more than one ${package} package." >&2
        exit 1
      fi
      llima_debs["${package}"]="${deb_path}"
      llima_versions["${package}"]="${version}"
      ;;
    simaai-*)
      if [[ -n "${runner_versions["${package}"]+x}" ]]; then
        echo "Install bundle contains more than one ${package} package." >&2
        exit 1
      fi
      runner_versions["${package}"]="${version}"
      runner_debs["${package}"]="${deb_path}"
      ;;
    *)
      echo "Install bundle contains unexpected package ${package}." >&2
      exit 1
      ;;
  esac
  if [[ "${LLIMA_INSTALLER_RUNTIME_ONLY}" != "ON" || "${package}" != "sima-lmm-dev" ]]; then
    debs+=("${deb_path}")
  fi
done < "${manifest_path}"

if [[ "${#seen_files[@]}" -eq 0 ]]; then
  echo "The LLiMa install manifest does not contain any Debian packages." >&2
  exit 1
fi

expected_version=""
for package in sima-lmm-core sima-lmm-cli sima-lmm-dev; do
  if [[ -z "${llima_debs["${package}"]:-}" ]]; then
    echo "Install bundle is missing ${package}." >&2
    exit 1
  fi
  version="${llima_versions["${package}"]}"
  if [[ -z "${version}" ]]; then
    echo "Unable to read the version of ${package}." >&2
    exit 1
  fi
  if [[ -z "${expected_version}" ]]; then
    expected_version="${version}"
  elif [[ "${version}" != "${expected_version}" ]]; then
    echo "Bundled LLiMa package versions do not match." >&2
    exit 1
  fi
done

# The bundle carries the exact Runner that sima-lmm-core depends on, and the
# packages that Runner pins exactly. Every other bundled simaai package is unexpected.
exact_pins() {
  tr ',' '\n' |
    sed -n 's/^[[:space:]]*\([a-z0-9][a-z0-9+.-]*\) (= \([^)[:space:]]*\))[[:space:]]*$/\1 \2/p'
}
exact_depends() {
  dpkg-deb -f "$1" Depends | exact_pins
}

if [[ -z "${runner_debs[simaai-runner]:-}" ]]; then
  echo "Install bundle is missing simaai-runner; rebuild the LLiMa bundle." >&2
  exit 1
fi
declare -A required_runner_versions=()
while read -r package version; do
  if [[ "${package}" == simaai-runner ]]; then
    required_runner_versions["${package}"]="${version}"
  fi
done < <(exact_depends "${llima_debs[sima-lmm-core]}")
if [[ -z "${required_runner_versions[simaai-runner]:-}" ]]; then
  echo "sima-lmm-core does not name an exact simaai-runner version; rebuild the LLiMa bundle." >&2
  exit 1
fi
while read -r package version; do
  required_runner_versions["${package}"]="${version}"
done < <(exact_depends "${runner_debs[simaai-runner]}")
for package in "${!required_runner_versions[@]}"; do
  if [[ "${runner_versions["${package}"]:-}" != "${required_runner_versions["${package}"]}" ]]; then
    echo "Install bundle is incomplete: it needs ${package} (= ${required_runner_versions["${package}"]})," \
      "but contains ${runner_versions["${package}"]:-no such package}." >&2
    exit 1
  fi
done
for package in "${!runner_versions[@]}"; do
  if [[ -z "${required_runner_versions["${package}"]+x}" ]]; then
    echo "Install bundle contains unexpected package ${package}." >&2
    exit 1
  fi
done

log "Validated ${#seen_files[@]} Debian package(s); LLiMa version ${expected_version}, simaai-runner ${runner_versions[simaai-runner]}."

# Core's NEAT packages that APT may remove when they need another Runner or Core
# build. 'sima-cli neat install core' installs them again as a matching set.
neat_removable=" sima-neat sima-neat-dev simaai-runtime simaai-scheduler simaai-scheduler-client-test-dev "
neat_unavailable="Until NEAT is installed again, NEAT vision pipelines and the NEAT Python and C++ API are unavailable. \
Restore NEAT with 'sima-cli neat install core'; that also replaces this LLiMa with the LLiMa of that NEAT release."

# Any other installed package that pins another Runner build would block this
# install. Stop before APT runs so that nothing on the board changes.
pin_conflicts=()
while IFS=$'\t' read -r status package version depends; do
  [[ "${status}" == installed ]] || continue
  [[ "${neat_removable}" != *" ${package} "* ]] || continue
  case "${package}" in
    sima-lmm-core|sima-lmm-cli|sima-lmm-dev) continue ;;
  esac
  [[ -z "${runner_versions["${package}"]+x}" ]] || continue
  while read -r name pinned; do
    bundled="${runner_versions["${name}"]:-}"
    if [[ -n "${bundled}" && "${pinned}" != "${bundled}" ]]; then
      pin_conflicts+=("${package} ${version} requires ${name} (= ${pinned}); this bundle contains ${name} ${bundled}")
    fi
  done < <(exact_pins <<< "${depends}")
done < <(dpkg-query -W -f='${db:Status-Status}\t${Package}\t${Version}\t${Depends}\n')
if (( ${#pin_conflicts[@]} )); then
  echo "Refusing to install: installed packages need a different Runner build than this LLiMa bundle." >&2
  printf '  %s\n' "${pin_conflicts[@]}" >&2
  echo "Remove or update those packages, or install the NEAT release that contains this LLiMa" \
    "with 'sima-cli neat install core' (or core@<version-or-ref>). Nothing was changed." >&2
  exit 1
fi

# Skip APT refresh because the board must already have the required platform packages.
# log "Refreshing APT package indexes."
# run_sudo apt-get update

apt_log="$(mktemp /tmp/install-llima-apt.XXXXXX)"
trap 'rm -f "${apt_log}"' EXIT
if ! apt-get install --simulate --reinstall --allow-downgrades "${debs[@]}" >"${apt_log}" 2>&1; then
  cat "${apt_log}" >&2
  echo "APT cannot satisfy the bundled LLiMa package transaction." >&2
  exit 1
fi
mapfile -t removed_packages < <(awk '$1 == "Remv" || $1 == "Purg" {print $2}' "${apt_log}")
allowed_removals=()
for package in "${removed_packages[@]}"; do
  if [[ "${neat_removable}" != *" ${package%%:*} "* ]]; then
    cat "${apt_log}" >&2
    echo "Refusing to install because APT would remove ${package}." >&2
    exit 1
  fi
  allowed_removals+=("${package%%:*}")
done

removal_options=(--no-remove)
if (( ${#allowed_removals[@]} )); then
  log "APT plans to remove Core packages: ${allowed_removals[*]}."
  log "${neat_unavailable}"
  # Check APT's locked transaction too. Its v2 hook supplies package, old version,
  # direction, new version and action. Package names here come from the allowlist above.
  guard='NR == 1 && $0 != "VERSION 2" {exit 1}
    NF == 0 {actions = 1}
    actions && $5 == "**REMOVE**" {
      if (!index(allowed, " " $1 " ")) {print "Refusing to remove " $1 > "/dev/stderr"; exit 1}
      print "[install_llima] Removing " $1 " " $2
    }'
  removal_options=(-o "DPkg::Tools::Options::/usr/bin/awk::Version=2"
                   -o "DPkg::Pre-Install-Pkgs::=/usr/bin/awk -v allowed=' ${allowed_removals[*]} ' '${guard}'")
fi

log "Installing LLiMa packages."
run_sudo apt-get install -y --reinstall --allow-downgrades "${removal_options[@]}" "${debs[@]}" | tee "${apt_log}"

for deb_path in "${debs[@]}"; do
  package="$(dpkg-deb -f "${deb_path}" Package)"
  bundled_version="$(dpkg-deb -f "${deb_path}" Version)"
  installed_version="$(dpkg-query -W -f='${Version}' "${package}" 2>/dev/null || true)"
  if [[ "${installed_version}" != "${bundled_version}" ]]; then
    echo "Installed ${package} version ${installed_version:-<missing>} does not match bundled version ${bundled_version}." >&2
    exit 1
  fi
done

if ! command -v llima >/dev/null 2>&1; then
  echo "LLiMa installation completed, but the llima command is unavailable." >&2
  exit 1
fi
llima --help >/dev/null
log "LLiMa ${expected_version} installed successfully."
mapfile -t removed_core < <(sed -n 's/^\[install_llima\] Removing //p' "${apt_log}")
if (( ${#removed_core[@]} )); then
  log "Removed Core packages: ${removed_core[*]}."
  log "${neat_unavailable}"
fi
