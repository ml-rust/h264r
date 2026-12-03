#!/usr/bin/env bash
# Stamp workspace crate versions from a release tag.
set -euo pipefail

VERSION="${1:?usage: stamp_version.sh <version>}"

perl -i -pe 'if (!$done && /^version = "/) { s/^version = ".*"/version = "'"$VERSION"'"/; $done=1 }' Cargo.toml
for dep in h264r-common h264r-decoder h264r-encoder; do
    perl -i -pe 's/^('"$dep"' = \{ path = "crates\/'"$dep"'", version = )"[^"]*"/$1"='"$VERSION"'"/' Cargo.toml
done

echo "Stamped workspace version -> $VERSION"
