#!/bin/sh
# Installs lnet on an Apple Silicon Mac:
#   curl -fsSL https://raw.githubusercontent.com/antinet-ai/localnet/main/install.sh | sh
# LNET_VERSION=0.1.0 picks a version; the default is the latest release.
set -eu
repo=antinet-ai/localnet
fail() {
    printf 'lnet install: %s\n' "$1" >&2
    exit 1
}
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || fail 'lnet runs only on Apple Silicon Macs'
if [ -n "${LNET_VERSION:-}" ]; then
    version=$LNET_VERSION
else
    version=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n 1)
fi
case "$version" in
    "" | *[!0-9.]* | .* | *.) fail "no release version found on github.com/$repo (got '$version')" ;;
esac
name="lnet-$version-macos-arm64"
url="https://github.com/$repo/releases/download/v$version"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/lnet-install.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
printf 'Downloading local net %s\n' "$version"
curl -fsSL -o "$tmp/$name.tar.gz" "$url/$name.tar.gz" || fail "could not download $url/$name.tar.gz"
curl -fsSL -o "$tmp/$name.tar.gz.sha256" "$url/$name.tar.gz.sha256" || fail "could not download $url/$name.tar.gz.sha256"
(cd "$tmp" && shasum -a 256 -c "$name.tar.gz.sha256" > /dev/null 2>&1) || fail 'the download does not match its checksum: nothing was installed'
dest="$HOME/.lnet/release"
mkdir -p "$dest"
rm -rf "${dest:?}/$name"
tar -xzf "$tmp/$name.tar.gz" -C "$dest"
(cd "$dest/$name" && shasum -a 256 -c SHA256SUMS > /dev/null 2>&1) || fail "the unpacked files in $dest/$name do not match SHA256SUMS"
bin="$HOME/.local/bin"
mkdir -p "$bin"
ln -sfn "$dest/$name/bin/lnet" "$bin/lnet"
printf 'Installed %s at %s\n' "$("$bin/lnet" --version)" "$bin/lnet"
# shellcheck disable=SC2016
case ":$PATH:" in
    *":$bin:"*) printf 'Run: lnet\n' ;;
    *) printf 'Add it to your PATH, then open a new terminal and run lnet:\n  echo '\''export PATH="$HOME/.local/bin:$PATH"'\'' >> ~/.zshrc\n' ;;
esac
