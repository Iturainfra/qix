#!/usr/bin/env bash
# Builds the Mac app and its disk image from the engine archive:
#   package_mac_app.sh <qix-engine-*.tar.gz> <qix-desktop program> <version> <output dir>
#
# The archive comes from package_mac_engine.sh. The app is qix.app: the menu bar program, qix-cli and
# qix-engine side by side in Contents/MacOS, because each looks for the others in its own folder.
#
# Without MAC_SIGN_IDENTITY it writes qix-<version>-macos-arm64-unsigned.dmg, for our own tests only:
# Gatekeeper refuses it on another Mac.
# With MAC_SIGN_IDENTITY ("Developer ID Application: ...") it signs with the hardened runtime, has Apple
# notarize the image with MAC_NOTARY_KEY (a .p8 file), MAC_NOTARY_KEY_ID and MAC_NOTARY_ISSUER, and writes
# qix-<version>-macos-arm64.dmg, its .sha256, and qix-app.rb, the Homebrew cask for that exact file.
set -euo pipefail

[ $# -eq 4 ] || { echo "usage: $0 <engine archive> <qix-desktop program> <version> <output dir>" >&2; exit 2; }
archive=$1 desktop=$2 version=$3 out=$4
root=$(cd "$(dirname "$0")/.." && pwd)
identity=${MAC_SIGN_IDENTITY:-}
fail() { echo "::error::$*" >&2; exit 1; }
# Apple takes one to three numbers; a development label such as 0.3.0.dev12 keeps its first three.
number=$(grep -oE '^[0-9]+(\.[0-9]+){0,2}' <<< "$version") || fail "the version $version does not start with a number"
if [ -n "$identity" ]; then
  [ -f "${MAC_NOTARY_KEY:-}" ] && [ -n "${MAC_NOTARY_KEY_ID:-}" ] && [ -n "${MAC_NOTARY_ISSUER:-}" ] ||
    fail "signing needs MAC_NOTARY_KEY, MAC_NOTARY_KEY_ID and MAC_NOTARY_ISSUER too"
fi

work=$(mktemp -d)
mounted=""
cleanup() {
  if [ -n "$mounted" ]; then hdiutil detach -quiet "$mounted" || hdiutil detach -quiet -force "$mounted" || true; fi
  rm -r "$work"
}
trap cleanup EXIT

mkdir "$work/engine" "$work/image" "$work/mount"
tar -C "$work/engine" --strip-components 1 -xzf "$archive"
app="$work/image/qix.app"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Frameworks" "$contents/Resources/licenses"
install -m 755 "$desktop" "$contents/MacOS/qix-desktop"
strip "$contents/MacOS/qix-desktop"
install -m 755 "$work/engine/bin/qix-cli" "$work/engine/bin/qix-engine" "$contents/MacOS/"
install -m 755 "$work"/engine/lib/*.dylib "$contents/Frameworks/"
install_name_tool -rpath @executable_path/../lib @executable_path/../Frameworks "$contents/MacOS/qix-engine"
cp "$work/engine/NOTICE" "$work/engine/LICENSE.mlx" "$contents/Resources/"
cp -R "$work/engine/licenses/" "$contents/Resources/licenses/"
python3 -I "$root/scripts/collect_rust_licenses.py" qix-desktop "$contents/Resources/licenses"
cp "$root/desktop/app/bundle/qix.icns" "$contents/Resources/qix.icns"
cp "$root/desktop/app/bundle/Info.plist" "$contents/Info.plist"
plutil -replace CFBundleShortVersionString -string "$number" "$contents/Info.plist"
plutil -replace CFBundleVersion -string "$number" "$contents/Info.plist"
plutil -lint -s "$contents/Info.plist"

for file in "$contents"/MacOS/* "$contents"/Frameworks/*.dylib; do
  [ "$(lipo -archs "$file")" = arm64 ] || fail "$file is not arm64 only"
  foreign=$(otool -L "$file" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/|@rpath/libtnd_)' || true)
  [ -z "$foreign" ] || fail "$file loads a library another Mac does not have: $foreign"
done

# Inside out: a bundle's signature covers the files in it.
sign() {
  if [ -n "$identity" ]; then codesign --force --options runtime --timestamp --sign "$identity" "$@"
  else codesign --force --sign - "$@"; fi
}
sign "$contents"/Frameworks/*.dylib
sign --identifier ai.itur.qix.engine "$contents/MacOS/qix-engine"
sign --identifier ai.itur.qix.cli "$contents/MacOS/qix-cli"
sign "$app"
codesign --verify --deep --strict "$app" || fail "qix.app has a broken signature"

ln -s /Applications "$work/image/Applications"
name="qix-${version}-macos-arm64"
[ -n "$identity" ] || name="$name-unsigned"
dmg="$work/$name.dmg"
hdiutil create -quiet -volname qix -srcfolder "$work/image" -fs HFS+ -format UDZO "$dmg"
if [ -n "$identity" ]; then
  codesign --timestamp --sign "$identity" "$dmg"
  xcrun notarytool submit "$dmg" --wait --timeout 30m \
    --key "$MAC_NOTARY_KEY" --key-id "$MAC_NOTARY_KEY_ID" --issuer "$MAC_NOTARY_ISSUER" | tee "$work/notary.txt"
  grep -q 'status: Accepted' "$work/notary.txt" || fail "Apple did not accept the image"
  xcrun stapler staple "$dmg"
fi

# Judge what a user gets: the programs, run from the mounted image.
hdiutil attach -quiet -nobrowse -readonly -mountpoint "$work/mount" "$dmg"
mounted="$work/mount"
programs="$mounted/qix.app/Contents/MacOS"
codesign --verify --deep --strict "$mounted/qix.app" || fail "the app in the image has a broken signature"
(cd / && "$programs/qix-engine" --help >/dev/null) || fail "qix-engine does not start from the image"
(cd / && "$programs/qix-cli" --help >/dev/null) || fail "qix-cli does not start from the image"
# The menu bar program has no --help. An unknown argument makes it load everything and leave with 2.
code=0; (cd / && "$programs/qix-desktop" --check-start 2>/dev/null) || code=$?
[ "$code" -eq 2 ] || fail "qix-desktop does not start from the image (exit $code)"
if [ -n "$identity" ]; then
  spctl --assess --type execute "$mounted/qix.app" || fail "Gatekeeper refuses qix.app"
fi

mkdir -p "$out"
cp "$dmg" "$out/"
(cd "$out" && shasum -a 256 "$name.dmg" > "$name.dmg.sha256" && cat "$name.dmg.sha256")
if [ -n "$identity" ]; then
  sed -e "s/@VERSION@/$version/" -e "s/@SHA256@/$(cut -d' ' -f1 "$out/$name.dmg.sha256")/" \
    "$root/desktop/app/bundle/qix-app.rb.in" > "$out/qix-app.rb"
fi
