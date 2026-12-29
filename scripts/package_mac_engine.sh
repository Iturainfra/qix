#!/usr/bin/env bash
# Packs qix-engine and qix-cli for macOS:
#   package_mac_engine.sh <cmake build dir> <qix-cli program> <version> <output dir>
#
# Writes <output dir>/qix-engine-<version>-macos-arm64.tar.gz and its .sha256. The archive holds one
# folder: bin/qix-engine, bin/qix-cli (it looks for the engine beside itself), lib/libtnd_paged_core.dylib,
# NOTICE, the vendored licences, and licenses/ with those of every Rust package in qix-cli.
# The build dir must be new: a second configure of the same one links abseil as shared libraries.
# It refuses to write an archive that would not start on another Mac: every library its files load
# must come from macOS or from the archive, and both programs must run from the unpacked archive.
# The files carry an ad-hoc signature only. Developer ID signing and notarization are not done here.
set -euo pipefail

[ $# -eq 4 ] || { echo "usage: $0 <cmake build dir> <qix-cli program> <version> <output dir>" >&2; exit 2; }
build=$1 cli=$2 version=$3 out=$4
root=$(cd "$(dirname "$0")/.." && pwd)
name="qix-engine-${version}-macos-arm64"
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
fail() { echo "::error::$*" >&2; exit 1; }

cmake --install "$build" --component qix_engine --prefix "$work/$name" --strip
# A build with the test feature reads the API key from a file; it must not ship.
if grep -q QIX_TEST_KEY_FILE "$cli"; then fail "$cli was built with the test-keys feature"; fi
install -m 755 "$cli" "$work/$name/bin/qix-cli"
cp "$root/NOTICE" "$work/$name/NOTICE"
cp "$root/csrc/metal/shaders/mlx/LICENSE" "$work/$name/LICENSE.mlx"
# The packages built into qix-cli, as cargo resolved them; each must have shipped a licence text.
(cd "$root/desktop" && cargo tree --locked -p qix-cli -e normal --target aarch64-apple-darwin --prefix none --format '{p}') |
  sort -u | awk '$1 !~ /^qix-/ {print $1 "-" substr($2, 2)}' > "$work/packages"
[ -s "$work/packages" ] || fail "cargo named no packages for qix-cli"
sources=$(cd "$root/desktop" && cargo metadata --locked --format-version 1 --filter-platform aarch64-apple-darwin |
  python3 -I -c 'import json,os,sys; [print(p["name"]+"-"+p["version"], os.path.dirname(p["manifest_path"]), sep="\t") for p in json.load(sys.stdin)["packages"]]')
while read -r package; do
  source=$(awk -F '\t' -v p="$package" '$1 == p {print $2}' <<< "$sources")
  mkdir -p "$work/$name/licenses/$package"
  find "$source" -maxdepth 1 -type f \( -iname 'licen[sc]e*' -o -iname 'copying*' -o -iname 'notice*' -o -iname 'unlicense*' \) \
    -exec cp {} "$work/$name/licenses/$package/" \;
  [ -n "$(ls "$work/$name/licenses/$package")" ] || fail "$package has no licence text to ship"
done < "$work/packages"

for file in "$work/$name"/bin/* "$work/$name"/lib/*.dylib; do
  [ "$(lipo -archs "$file")" = arm64 ] || fail "$file is not arm64 only"
  codesign --verify "$file" || fail "$file has a broken signature"
  # The first line names the file; a dylib then lists its own @rpath name, which is allowed.
  foreign=$(otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/|@rpath/libtnd_)' || true)
  [ -z "$foreign" ] || fail "$file loads a library another Mac does not have: $foreign"
  paths=$(otool -l "$file" | awk '/LC_RPATH/ {r=1} r && $1 == "path" {print $2; r=0}' | grep -v '^@' || true)
  [ -z "$paths" ] || fail "$file searches a folder of the build machine: $paths"
done

mkdir -p "$out"
tar -C "$work" -czf "$out/$name.tar.gz" "$name"
mkdir "$work/unpacked"
tar -C "$work/unpacked" -xzf "$out/$name.tar.gz"
(cd / && "$work/unpacked/$name/bin/qix-engine" --help >/dev/null) || fail "qix-engine --help failed from the unpacked archive"
(cd / && "$work/unpacked/$name/bin/qix-cli" --help >/dev/null) || fail "qix-cli --help failed from the unpacked archive"
(cd "$out" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256" && cat "$name.tar.gz.sha256")
