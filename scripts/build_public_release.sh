#!/usr/bin/env bash
#
# build_public_release.sh — assemble a clean, public, open-source snapshot of
# pcet_engine for archival (Zenodo) and/or a standalone public GitHub repo.
#
# It copies ONLY an explicit allowlist of files/dirs into dist/pcet-engine/,
# deliberately EXCLUDING anything business/IP/infra-sensitive, then zips it.
#
# Run from the pcet_engine package root:  bash scripts/build_public_release.sh
#
set -euo pipefail

VERSION="0.1.0"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # packages/pcet_engine/
DEST_ROOT="${SRC}/dist"
DEST="${DEST_ROOT}/pcet-engine"

# --- Allowlist: only these top-level entries go public ----------------------
INCLUDE=(
  "__init__.py"
  "cli.py"
  "pyproject.toml"
  "README.md"
  "LICENSE"
  "NOTICE"
  "CITATION.cff"
  ".zenodo.json"
  ".gitignore"
  "Dockerfile"
  "docker-compose.yml"
  ".dockerignore"
  "core"
  "parsers"
  "benchmarks"
  "tests"
  "data"
  "api"
  "notebooks"
)

# --- Explicitly NOT copied (documented here for auditability) ---------------
# STRATEGY.py            competitive/IP strategy memo
# PROVISIONAL_PATENT.md  patent application draft
# infra/                 Terraform, AWS, secrets/
# outreach/              outreach emails
# landing/               marketing landing page
# scripts/               deploy.sh (this build script is the only public one,
#                        re-added below)
# docs/                  internal outline + unpublished deuterium preprint
# paper/                 manuscript build tree (paper is published separately)

echo ">> Cleaning ${DEST}"
rm -rf "${DEST}"
mkdir -p "${DEST}/scripts"

echo ">> Copying allowlist"
for item in "${INCLUDE[@]}"; do
  if [ -e "${SRC}/${item}" ]; then
    cp -R "${SRC}/${item}" "${DEST}/${item}"
  else
    echo "   !! missing (skipped): ${item}"
  fi
done

# Re-add only this build script under scripts/ so the release documents how it
# was assembled (deploy.sh is intentionally omitted).
cp "${SRC}/scripts/build_public_release.sh" "${DEST}/scripts/build_public_release.sh"

# paper/ is excluded wholesale (manuscript build tree), but the drift guard is
# the one file from it that belongs in a public release: tests/test_paper_numbers.py
# invokes it, and it is the control that recomputes every asserted manuscript
# number from benchmarks/systems.py. Shipping it keeps the suite green in the
# public tree and lets a reader verify the control rather than take it on trust.
mkdir -p "${DEST}/paper"
cp "${SRC}/paper/recompute_paper_numbers.py" "${DEST}/paper/recompute_paper_numbers.py"

echo ">> Pruning caches / artifacts"
find "${DEST}" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "${DEST}" -name "*.pyc"        -type f -delete
find "${DEST}" -name ".DS_Store"    -type f -delete
find "${DEST}" -name ".pytest_cache" -type d -prune -exec rm -rf {} +
find "${DEST}" -name "*.egg-info"   -type d -prune -exec rm -rf {} +

echo ">> Sensitivity re-scan (should print nothing)"
if grep -rniE --exclude="build_public_release.sh" "AKIA|829578222807|secret_key|BEGIN RSA PRIVATE|prod\.tfvars" "${DEST}" 2>/dev/null; then
  echo "   !! SENSITIVE MATCH FOUND — aborting"; exit 1
fi

echo ">> File count: $(find "${DEST}" -type f | wc -l | tr -d ' ') files"

echo ">> Zipping"
( cd "${DEST_ROOT}" && zip -rq "pcet-engine-${VERSION}.zip" "pcet-engine" )

echo ">> Done:"
echo "   tree: ${DEST}"
echo "   zip:  ${DEST_ROOT}/pcet-engine-${VERSION}.zip"
