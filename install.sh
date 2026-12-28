#!/bin/sh
# Installs the owlore command for this user, on Linux and macOS. The copy attached to a release knows its repository:
#   curl -fsSL https://github.com/OwloreAI/owlore/releases/latest/download/install.sh | sh
# It takes the latest release from GitHub, checks it against the digest GitHub publishes, and puts one file in
# ~/.local/bin (or OWLORE_BIN). Nothing else is written, and no administrator rights are asked for.
set -eu
repo=${OWLORE_REPO:-@REPO@}; bin=${OWLORE_BIN:-$HOME/.local/bin}
die() { echo "owlore: $1" >&2; exit 1; }
case "$repo" in @*) die "set OWLORE_REPO to the GitHub repository of the releases, such as owner/owlore" ;; esac
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Darwin-x86_64) target=x86_64-apple-darwin ;;
  *) die "no ready-made program for $(uname -s) $(uname -m) yet. Build it: https://github.com/$repo" ;;
esac
command -v curl >/dev/null || die "curl is needed"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
curl -fsSL "${OWLORE_API:-https://api.github.com}/repos/$repo/releases/latest" -o "$tmp/r.json" || die "no release found, or GitHub does not answer"
tag=$(sed -n 's/^ *"tag_name": *"\([^"]*\)".*/\1/p' "$tmp/r.json" | head -1); [ -n "$tag" ] || die "no release found"
file="owlore-$tag-$target.tar.gz"
grep -q "\"name\": *\"$file\"" "$tmp/r.json" || die "$tag has no file for $target yet. Build it: https://github.com/$repo"
# the digest follows the name in the description of each file
want=$(awk -v f="\"$file\"" 'index($0, "\"name\"") && index($0, f) { on = 1 } on && index($0, "\"digest\"") { match($0, /sha256:[0-9a-f]+/); print substr($0, RSTART + 7, RLENGTH - 7); exit }' "$tmp/r.json")
[ -n "$want" ] || die "GitHub published no digest for $file, so it cannot be checked. Nothing was installed"
echo "Owlore $tag for $target"
curl -fL --progress-bar "${OWLORE_FILES:-https://github.com/$repo/releases/download}/$tag/$file" -o "$tmp/$file" || die "the download failed"
if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$file" | cut -d' ' -f1); else got=$(shasum -a 256 "$tmp/$file" | cut -d' ' -f1); fi
[ "$got" = "$want" ] || die "the file does not match what GitHub published. Nothing was installed"
tar xzf "$tmp/$file" -C "$tmp"; mkdir -p "$bin"; mv -f "$tmp/${file%.tar.gz}/owlore" "$bin/owlore.new"; chmod 755 "$bin/owlore.new"; mv -f "$bin/owlore.new" "$bin/owlore"
echo "Installed in $bin/owlore"
case ":$PATH:" in *":$bin:"*) echo "Type: owlore" ;; *) echo "Add it to your PATH, then type owlore:"; echo "  export PATH=\"$bin:\$PATH\"" ;; esac
