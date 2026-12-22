#!/usr/bin/env bash
set -eu

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$REPO/data/input/benchmarks"
DEST="$PARENT/sustainbench_kenya"
ARCHIVE="crop_type_kenya.zip"
URL="https://drive.usercontent.google.com/download?id=1434NDGzuqahT38ZsmmR2wrc7vxcjUi9F&export=download&confirm=t"
EXPECTED_SHA256="37280f18b135d749a2033479f70ea6bcfe31f3ffe631c5a1c7d37c7cfff29273"
EXPECTED_BYTES="19153497"
EXPECTED_NPY_FILES="5746"
EXPECTED_CANONICAL_ROWS="5685"

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

file_bytes() {
    if stat -f '%z' "$1" >/dev/null 2>&1; then
        stat -f '%z' "$1"
    else
        stat -c '%s' "$1"
    fi
}

validate_release() {
    archive_path="$1"
    actual_sha256="$(sha256_file "$archive_path")"
    actual_bytes="$(file_bytes "$archive_path")"
    if [ "$actual_sha256" != "$EXPECTED_SHA256" ]; then
        echo "SustainBench Kenya SHA-256 mismatch: $actual_sha256" >&2
        return 1
    fi
    if [ "$actual_bytes" != "$EXPECTED_BYTES" ]; then
        echo "SustainBench Kenya byte-size mismatch: $actual_bytes" >&2
        return 1
    fi
    unzip -tq "$archive_path" >/dev/null
    npy_files="$(unzip -Z1 "$archive_path" | awk '/^timeseries\/.*\.npy$/ {n++} END {print n+0}')"
    canonical_rows="$(
        unzip -p "$archive_path" crop_type_kenya_2017_metadata.csv |
            awk -F, 'NR > 1 && $4 != "pilot" && $2 != "" {n++} END {print n+0}'
    )"
    if [ "$npy_files" != "$EXPECTED_NPY_FILES" ]; then
        echo "SustainBench Kenya NPY count mismatch: $npy_files" >&2
        return 1
    fi
    if [ "$canonical_rows" != "$EXPECTED_CANONICAL_ROWS" ]; then
        echo "SustainBench Kenya canonical-row count mismatch: $canonical_rows" >&2
        return 1
    fi
}

if [ -f "$DEST/$ARCHIVE" ]; then
    validate_release "$DEST/$ARCHIVE"
    echo "SustainBench Kenya already verified at $DEST/$ARCHIVE"
    exit 0
fi
if [ -e "$DEST" ]; then
    echo "Refusing to replace incomplete or foreign directory: $DEST" >&2
    exit 1
fi

mkdir -p "$PARENT"
STAGING="$(mktemp -d "$PARENT/.sustainbench_kenya.XXXXXX")"
curl -L --fail --retry 3 -o "$STAGING/$ARCHIVE" "$URL"
validate_release "$STAGING/$ARCHIVE"
printf '%s\n' \
    '{' \
    '  "dataset": "SustainBench Kenya crop type mapping",' \
    '  "release_year": 2017,' \
    "  \"archive_bytes\": $EXPECTED_BYTES," \
    "  \"archive_sha256\": \"$EXPECTED_SHA256\"," \
    "  \"source_url\": \"$URL\"" \
    '}' >"$STAGING/release.json"
mv "$STAGING" "$DEST"
echo "SustainBench Kenya downloaded and verified at $DEST/$ARCHIVE"
