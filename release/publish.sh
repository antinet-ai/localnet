#!/bin/sh
# Builds, signs, notarizes, checks and publishes one GitHub release from the owner's Mac.
set -eu
fail() {
    printf 'publish: %s\n' "$1" >&2
    exit 1
}
[ "$#" -eq 1 ] || { echo 'usage: sh release/publish.sh MAJOR.MINOR.PATCH' >&2; exit 2; }
version=$1
case "$version" in
    *[!0-9.]* | .* | *. | *..* | *.*.*.*) fail "not a MAJOR.MINOR.PATCH version: $version" ;;
    *.*.*) ;;
    *) fail "not a MAJOR.MINOR.PATCH version: $version" ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
remote=${LNET_REMOTE:-upstream}
repo=antinet-ai/localnet
tag="v$version"
name="lnet-$version-macos-arm64"

[ -n "${LNET_SIGN_ID:-}" ] || fail 'set LNET_SIGN_ID to a "Developer ID Application: ..." identity from: security find-identity -v -p codesigning'
[ -n "${LNET_NOTARY_PROFILE:-}" ] || fail 'set LNET_NOTARY_PROFILE to the profile you stored with: xcrun notarytool store-credentials'
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail 'commit or stash your changes first: a release must match a pushed commit'
git fetch -q "$remote" main
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$remote/main")" ] || fail "HEAD is not $remote/main: push or pull first"
! git rev-parse -q --verify "refs/tags/$tag" > /dev/null || fail "tag $tag already exists here"
! git ls-remote --exit-code --tags "$remote" "refs/tags/$tag" > /dev/null 2>&1 || fail "tag $tag already exists on $remote"
security find-identity -v -p codesigning | grep -qF "\"$LNET_SIGN_ID\"" || fail "no valid signing identity named: $LNET_SIGN_ID"
xcrun notarytool history --keychain-profile "$LNET_NOTARY_PROFILE" > /dev/null 2>&1 || fail "notary profile $LNET_NOTARY_PROFILE does not sign in: store it again with xcrun notarytool store-credentials"
command -v gh > /dev/null || fail 'the GitHub CLI (gh) is needed to create the release'

zig=${ZIG:-$root/.zig-toolchain/zig-aarch64-macos-$(cat "$root/.zig-version")/zig}
xgrammar=$HOME/.cache/lnet/xgrammar-v0.2.8
[ -d "$xgrammar/.git" ] || git clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules https://github.com/mlc-ai/xgrammar "$xgrammar"
"$zig" build dist -Dversion="$version" -Dxgrammar="$xgrammar"

work=$(mktemp -d "${TMPDIR:-/tmp}/lnet-publish.XXXXXX")
tar -xzf "$root/zig-out/dist/$name.tar.gz" -C "$work"
stage="$work/$name"
for lib in "$stage"/lib/*.dylib; do
    codesign --force --sign "$LNET_SIGN_ID" --options runtime --timestamp "$lib"
done
codesign --force --sign "$LNET_SIGN_ID" --options runtime --timestamp --entitlements "$root/release/entitlements.plist" "$stage/bin/lnet"
for file in "$stage/bin/lnet" "$stage"/lib/*.dylib; do codesign --verify --strict "$file"; done

ditto -c -k --keepParent "$stage" "$work/notarize.zip"
xcrun notarytool submit "$work/notarize.zip" --keychain-profile "$LNET_NOTARY_PROFILE" --wait > "$work/notary.txt"
grep -q 'status: Accepted' "$work/notary.txt" || { cat "$work/notary.txt" >&2; fail 'Apple did not accept the notarization (see above; xcrun notarytool log ID shows why)'; }

# Signing changed the files: hash them again and pack as package.sh does.
(cd "$stage"; find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r file; do shasum -a 256 "$file"; done) > "$stage/SHA256SUMS"
out="$root/zig-out/release"
mkdir -p "$out"
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata --uid 0 --gid 0 --uname root --gname root -czf "$out/$name.tar.gz" -C "$work" "$name"
(cd "$out"; shasum -a 256 "$name.tar.gz") > "$out/$name.tar.gz.sha256"
sh "$root/release/smoke.sh" "$out/$name.tar.gz" "$version"

previous=$(git describe --tags --abbrev=0 2> /dev/null || true)
{
    # shellcheck disable=SC2016
    printf '## Install\n\n```bash\ncurl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh\n```\n\n' "$repo"
    printf 'Apple Silicon Macs with macOS 13 or later. Signed and notarized by Apple.\n\n## Changes\n\n'
    if [ -n "$previous" ]; then git log --format='- %s' "$previous..HEAD"; else git log --format='- %s' HEAD; fi
} > "$work/notes.md"
git tag -a "$tag" -m "lnet $version"
git push -q "$remote" "refs/tags/$tag"
gh release create "$tag" -R "$repo" --verify-tag --title "local net $version" --notes-file "$work/notes.md" \
    "$out/$name.tar.gz" "$out/$name.tar.gz.sha256"
printf 'published %s: https://github.com/%s/releases/tag/%s\n' "$name" "$repo" "$tag"
