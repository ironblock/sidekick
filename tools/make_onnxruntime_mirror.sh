#!/bin/sh
# Build the assets of sidekick's ONNX Runtime mirror release, the fallback
# tools/fetch_onnxruntime.sh uses (D40).
#
#   tools/make_onnxruntime_mirror.sh <out dir> <archives dir>
#
# <archives dir> holds Microsoft's onnxruntime-osx-arm64-1.28.3.tgz, which
# can no longer be downloaded (its pin is in fetch_onnxruntime.sh's header).
# <out dir> must be empty or absent. It receives exactly:
#   - microsoft.ml.onnxruntime.1.23.2.nupkg: NuGet's package for Intel
#     macOS, downloaded from nuget.org and checked against the SHA512
#     nuget.org's catalog publishes for it;
#   - onnxruntime-osx-arm64-1.28.3.tgz: Microsoft's archive, from
#     <archives dir>;
#   - onnxruntime-linux-{x64,aarch64}-1.28.3.{libonnxruntime.so.1.28.3,
#     LICENSE,ThirdPartyNotices.txt}: Microsoft's library and notices as
#     sidekick v0.17.0's release archives carry them, unmodified, since no
#     copy of Microsoft's Linux archives is kept;
#   - SHA256SUMS for all of them.
# Every file is fetched and checked by fetch_onnxruntime.sh itself, so its
# pins are the only ones; nothing comes from an existing mirror. The script
# then fetches every platform from <out dir> alone, as the mirror would
# serve it.
#
# Publishing the mirror is a maintainer's step, once per set of pins, on a
# repository with immutable releases turned on, so the assets can't change
# once the release is published. A new set of pins gets a new tag
# (onnxruntime-mirror-2, ...) and leaves the old release in place. Create
# it as a draft, attach the assets, then publish it; it must not become the
# repository's latest release:
#
#   tools/make_onnxruntime_mirror.sh <out dir> <archives dir>
#   gh release create <MIRROR_TAG> --draft --latest=false \
#       --target <commit whose fetch_onnxruntime.sh names MIRROR_TAG> \
#       --title "ONNX Runtime mirror (<MIRROR_TAG>)" --notes "..." <out dir>/*
#   gh release edit <MIRROR_TAG> --draft=false
#
# Then check the fallback against it, for every platform:
#   SIDEKICK_ORT_NUGET_URL=file:///nonexistent SIDEKICK_ORT_ARCHIVE_URL=file:///nonexistent \
#       tools/fetch_onnxruntime.sh <empty dir> <platform>
set -eu

usage="usage: make_onnxruntime_mirror.sh <out dir> <archives dir>"
out=${1:?$usage}
archives=${2:?$usage}
here=$(cd -P -- "$(dirname "$0")" >/dev/null && pwd)
fetch=$here/fetch_onnxruntime.sh
archives=$(cd -P -- "$archives" >/dev/null && pwd)
if [ -e "$out" ] && [ -n "$(ls -A "$out")" ]; then
    echo "$out isn't empty" >&2
    exit 1
fi
mkdir -p "$out"
out=$(cd -P -- "$out" >/dev/null && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
none=file:///nonexistent
# A file:// URL for absolute path $1, with the characters a URL gives
# meaning to (%, space, #, ?) percent-encoded; curl decodes them. The fetch
# script runs curl with --globoff, so [ ] { } need no encoding.
file_url() {
    printf 'file://%s' "$(printf '%s' "$1" | sed -e 's/%/%25/g' -e 's/ /%20/g' -e 's/#/%23/g' -e 's/?/%3F/g')"
}

# Intel macOS: nuget.org only.
SIDEKICK_ORT_NUGET_URL=https://api.nuget.org/v3-flatcontainer SIDEKICK_ORT_MIRROR_URL=$none \
    "$fetch" "$work" osx-x86_64 >/dev/null
pkg=microsoft.ml.onnxruntime.1.23.2.nupkg
published=$(curl -fsSL "https://api.nuget.org/v3/registration5-semver1/microsoft.ml.onnxruntime/1.23.2.json" \
    | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["catalogEntry"])' \
    | xargs curl -fsSL \
    | python3 -I -c 'import json, sys; d = json.load(sys.stdin); assert d["packageHashAlgorithm"] == "SHA512"; print(d["packageHash"])')
got=$(openssl dgst -sha512 -binary "$work/$pkg" | openssl base64 -A)
if [ "$got" != "$published" ]; then
    echo "$pkg: SHA512 $got, nuget.org's catalog says $published" >&2
    exit 1
fi
cp "$work/$pkg" "$out/"

# Apple silicon: Microsoft's archive, from <archives dir> only.
SIDEKICK_ORT_MIRROR_URL="$(file_url "$archives")" SIDEKICK_ORT_ARCHIVE_URL=$none \
    "$fetch" "$work" osx-arm64 >/dev/null
cp "$work/onnxruntime-osx-arm64-1.28.3.tgz" "$out/"

# Linux: the three files from sidekick v0.17.0's archives.
for platform in linux-x64 linux-aarch64; do
    name=onnxruntime-$platform-1.28.3
    SIDEKICK_ORT_MIRROR_URL=$none "$fetch" "$work" "$platform" >/dev/null
    cp "$work/$name/lib/libonnxruntime.so.1.28.3" "$out/$name.libonnxruntime.so.1.28.3"
    cp "$work/$name/LICENSE" "$out/$name.LICENSE"
    cp "$work/$name/ThirdPartyNotices.txt" "$out/$name.ThirdPartyNotices.txt"
done

(
    cd "$out"
    if command -v sha256sum >/dev/null; then
        sha256sum -- * > SHA256SUMS
    else
        shasum -a 256 -- * > SHA256SUMS
    fi
)

# The mirror alone must serve every platform.
for platform in osx-arm64 osx-x86_64 linux-x64 linux-aarch64; do
    SIDEKICK_ORT_NUGET_URL=$none SIDEKICK_ORT_ARCHIVE_URL=$none SIDEKICK_ORT_MIRROR_URL="$(file_url "$out")" \
        "$fetch" "$work/check" "$platform" >/dev/null 2>&1 \
        || { echo "the mirror in $out doesn't serve $platform" >&2; exit 1; }
done
echo "mirror assets for $(sed -n 's/^MIRROR_TAG=//p' "$fetch") in $out:" >&2
ls -l "$out" >&2
