#!/bin/sh
# Fetch the ONNX Runtime the onnx backend is pinned to (D40), verify it, and
# print the path of its shared library: set ORT_DYLIB_PATH to it, or copy it
# beside sidekickd. Its LICENSE and ThirdPartyNotices.txt land one directory
# above the library, as in Microsoft's own archives; the release workflow
# ships them beside the library.
#
#   tools/fetch_onnxruntime.sh <dest dir> [platform]
#
# platform: osx-arm64, osx-x86_64, linux-x64 or linux-aarch64 (default: this
# machine's). Intel macOS is pinned to 1.23.2, the last release Microsoft
# built for it; the others to 1.28.3.
#
# Where it comes from (D40), each source tried in order when the one before
# fails or serves anything but the pinned bytes:
# 1. Every platform: Microsoft's release archive,
#    onnxruntime-<platform>-<version>.tgz from the v<version> release of
#    github.com/microsoft/onnxruntime.
# 2. osx-x86_64: Microsoft's Microsoft.ML.OnnxRuntime 1.23.2 package on
#    nuget.org, where a published version can't change. Its
#    runtimes/osx-x64/native/libonnxruntime.dylib is byte-identical to the
#    archive's library, but its LICENSE and ThirdPartyNotices.txt carry other
#    text than the archive's, so each pair has pins of its own, and an Intel
#    install carries one source's pair whole.
#    osx-arm64, linux-x64 and linux-aarch64: sidekick v0.17.0's release
#    archive, which bundles the library, LICENSE and ThirdPartyNotices.txt as
#    release.yml copied them, unmodified and not re-signed, out of
#    Microsoft's archive.
#
# Every download is checked against its pinned sha256 before it is used or
# opened, and the library, LICENSE and ThirdPartyNotices.txt against theirs
# before they are moved into place. On every run, a folder already in place
# is checked the same way and, if any file is missing or doesn't match,
# fetched again; it is replaced only by a copy that passes, and kept if none
# can be fetched. Nothing unverified is used. The libraries are the ones
# sidekick 0.17.0 ships, byte for byte. The archives' pins are the digests
# GitHub publishes for Microsoft's release assets; the package's was computed
# from the nuget.org download and agrees with the SHA512 nuget.org's catalog
# publishes for it; v0.17.0's are its own release's asset digests.
#
# The download URLs can be overridden, to test the fallbacks or to fetch
# from a local copy (curl takes file:// URLs); the pins can't:
#   SIDEKICK_ORT_UPSTREAM_URL default https://github.com/microsoft/onnxruntime/releases/download
#   SIDEKICK_ORT_NUGET_URL    default https://api.nuget.org/v3-flatcontainer
#   SIDEKICK_ORT_ARCHIVE_URL  default sidekick v0.17.0's download URL
set -eu

dest=${1:?usage: fetch_onnxruntime.sh <dest dir> [platform]}
platform=${2:-}
if [ -z "$platform" ]; then
    case "$(uname -s)/$(uname -m)" in
        Darwin/arm64) platform=osx-arm64 ;;
        Darwin/x86_64) platform=osx-x86_64 ;;
        Linux/x86_64) platform=linux-x64 ;;
        Linux/aarch64) platform=linux-aarch64 ;;
        *) echo "no pinned ONNX Runtime build for $(uname -s)/$(uname -m)" >&2; exit 1 ;;
    esac
fi
# Per platform: the version; the sha256 of Microsoft's archive (tgz_sha), of
# the library, and of the archive's ThirdPartyNotices.txt; and the fallback's
# pins: NuGet's package (pkg_sha) with its own LICENSE and notices
# (nuget_lic_sha, nuget_tpn_sha), or sidekick v0.17.0's archive for the
# target (target, archive_sha). Those are set empty first, so a variable from
# the environment can't stand in for one a platform lacks.
pkg_sha= nuget_lic_sha= nuget_tpn_sha= target= archive_sha=
case "$platform" in
    osx-x86_64) VERSION=1.23.2
        tgz_sha=d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6
        lib_sha=8c9c78de65ea3786f987c0d980e9c1b13a3a5fbc6b3e2965ba05b450e6e4c054
        tpn_sha=e9e90971a8e75a9a8ac0c6412e29c1202d079998389915aa485f46c816c3b4cc
        pkg_sha=25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a
        nuget_lic_sha=c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674
        nuget_tpn_sha=e00f828e0a33de591a355ae6606d2625f5758da7d2c844db7821c9dd3e3647b6 ;;
    osx-arm64) VERSION=1.28.3 target=aarch64-apple-darwin
        tgz_sha=c436bd9f47dbce6f6311ccc21de97f829b3c862c09d24aa321958cb72f0a1d32
        lib_sha=0c8707e83b3389849d03a3264308e905169b94b546f84df6bf662649bd89c3bb
        archive_sha=9e9a5d26610303a05c5a83c07c83fdb1c453061d3a54791b53e5e51c2f4894f7 ;;
    linux-x64) VERSION=1.28.3 target=x86_64-unknown-linux-gnu
        tgz_sha=db14e4863bd37893fc59729d986ab2a0d043d10b7d44da1913c4982b7e3d009c
        lib_sha=5a1ce74e56e8c4b278d5a9e9d12b7192d9f70811084dde9616da4fa1710efc5a
        archive_sha=105dff5ef2757f876adc5321c259dfe063a08238540e46c6cb23c6f3daf235a0 ;;
    linux-aarch64) VERSION=1.28.3 target=aarch64-unknown-linux-gnu
        tgz_sha=6c6b1ae96d7b0be9f555092857c6a4f2b0b5587a5298d732d9e52e8253038ce7
        lib_sha=c17d9c3b522c69594ef2b077d7f27a92ff0635d9df0c68c8997b7cad7bf71c61
        archive_sha=f9d38b4040bc041f8d9833d1e5df65ee9820dce355cf50645ff369f01e081c35 ;;
    *) echo "unknown platform $platform" >&2; exit 1 ;;
esac
# The LICENSE of all four archives, and the 1.28.3 archives' notices.
lic_sha=2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c
if [ "$VERSION" = 1.28.3 ]; then
    tpn_sha=0e07b95f3a8d6230037707c5c4a2b554d12c4cb67369669ac255635528ffcee2
fi
case "$platform" in
    osx-*) lib=libonnxruntime.$VERSION.dylib bundled=libonnxruntime.dylib ;;
    *) lib=libonnxruntime.so.$VERSION bundled=libonnxruntime.so ;;
esac

upstream_url=${SIDEKICK_ORT_UPSTREAM_URL:-https://github.com/microsoft/onnxruntime/releases/download}
nuget_url=${SIDEKICK_ORT_NUGET_URL:-https://api.nuget.org/v3-flatcontainer}
archive_url=${SIDEKICK_ORT_ARCHIVE_URL:-https://github.com/ironblock/sidekick/releases/download/v0.17.0}

# The sha256 of file $1; fails if the file can't be hashed. Without a
# sha256 tool nothing can be checked, so that fails here, up front.
if command -v sha256sum >/dev/null 2>&1; then
    sha256() { out=$(sha256sum "$1") && printf '%s\n' "${out%% *}"; }
elif command -v shasum >/dev/null 2>&1; then
    sha256() { out=$(shasum -a 256 "$1") && printf '%s\n' "${out%% *}"; }
else
    echo "fetch_onnxruntime.sh needs sha256sum or shasum to check what it fetches" >&2
    exit 1
fi

# Whether file $1 has sha256 $2; if $3 is set, print why it hasn't, naming
# $3 (the file, or the URL it came from).
matches() {
    if [ ! -f "$1" ]; then
        [ -z "${3:-}" ] || echo "$3: missing" >&2
        return 1
    elif ! got=$(sha256 "$1"); then
        [ -z "${3:-}" ] || echo "$3: can't be read" >&2
        return 1
    elif [ "$got" != "$2" ]; then
        [ -z "${3:-}" ] || echo "$3: sha256 $got, expected $2" >&2
        return 1
    fi
}

# Print each of the library, LICENSE and ThirdPartyNotices.txt under $1
# (a folder laid out as $name) that is missing, can't be read or doesn't
# match its pin; fail if any is. On Intel, NuGet's LICENSE and notices,
# both of them, pass too.
mismatches() {
    bad=0
    matches "$1/lib/$lib" "$lib_sha" "$1/lib/$lib" || bad=1
    if [ -n "$nuget_lic_sha" ] && matches "$1/LICENSE" "$nuget_lic_sha" &&
        matches "$1/ThirdPartyNotices.txt" "$nuget_tpn_sha"; then
        return $bad
    fi
    notices=0
    matches "$1/LICENSE" "$lic_sha" "$1/LICENSE" || notices=1
    matches "$1/ThirdPartyNotices.txt" "$tpn_sha" "$1/ThirdPartyNotices.txt" || notices=1
    if [ "$notices" = 1 ] && [ -n "$nuget_lic_sha" ]; then
        echo "(or NuGet's pair: LICENSE $nuget_lic_sha, ThirdPartyNotices.txt $nuget_tpn_sha)" >&2
    fi
    [ "$bad" = 0 ] && [ "$notices" = 0 ]
}

# Download $1 to $2 only if its sha256 is $3; a file already at $2 is kept
# if it matches. Fails (without exiting) on a download error or a mismatch.
fetch_verified() {
    if matches "$2" "$3"; then
        return 0
    fi
    part=$2.part
    rm -f "$2" "$part"
    # --globoff: a URL is fetched as written, [ ] and { } included.
    if ! curl -fsSL --globoff --retry 3 -o "$part" "$1"; then
        echo "can't download $1" >&2
        rm -f "$part"
        return 1
    fi
    matches "$part" "$3" "$1" || { rm -f "$part"; return 1; }
    mv "$part" "$2"
    part=
}

name=onnxruntime-$platform-$VERSION
# Each source puts the library at $tmp/$name/lib/$lib and the two notices
# at $tmp/$name/, from downloads kept in $dest, or fails without exiting.
from_microsoft() {
    fetch_verified "$upstream_url/v$VERSION/$name.tgz" "$dest/$name.tgz" "$tgz_sha" || return 1
    # The whole archive, as Microsoft lays it out: the Intel one names its
    # members ./$name/..., the others $name/....
    tar -xzf "$dest/$name.tgz" -C "$tmp"
}
from_nuget() {
    pkg=microsoft.ml.onnxruntime.$VERSION.nupkg
    fetch_verified "$nuget_url/microsoft.ml.onnxruntime/$VERSION/$pkg" "$dest/$pkg" "$pkg_sha" || return 1
    unzip -q "$dest/$pkg" runtimes/osx-x64/native/libonnxruntime.dylib LICENSE ThirdPartyNotices.txt -d "$tmp" &&
        mv "$tmp/runtimes/osx-x64/native/libonnxruntime.dylib" "$tmp/$name/lib/$lib" &&
        mv "$tmp/LICENSE" "$tmp/ThirdPartyNotices.txt" "$tmp/$name/"
}
from_v0170() {
    release=sidekick-v0.17.0-$target
    fetch_verified "$archive_url/$release.tar.gz" "$dest/$release.tar.gz" "$archive_sha" || return 1
    tar -xzf "$dest/$release.tar.gz" -C "$tmp" "$release/$bundled" \
        "$release/ONNXRUNTIME_LICENSE" "$release/ONNXRUNTIME_THIRD_PARTY_NOTICES.txt" &&
        mv "$tmp/$release/$bundled" "$tmp/$name/lib/$lib" &&
        mv "$tmp/$release/ONNXRUNTIME_LICENSE" "$tmp/$name/LICENSE" &&
        mv "$tmp/$release/ONNXRUNTIME_THIRD_PARTY_NOTICES.txt" "$tmp/$name/ThirdPartyNotices.txt"
}
fresh() {
    rm -rf "$tmp"
    mkdir -p "$tmp/$name/lib"
}

path() { echo "$(cd -P -- "$dest/$name/lib" >/dev/null && pwd)/$lib"; }

mkdir -p "$dest"
if [ -d "$dest/$name" ]; then
    if mismatches "$dest/$name"; then
        path
        exit 0
    fi
    echo "$dest/$name doesn't match its pins; fetching it again (it stays until a copy that matches replaces it)" >&2
fi
# Fetch and check beside, then replace any folder in place only with a copy
# that passes, so a failed or interrupted run never leaves a folder that
# looks finished, nor removes one it couldn't replace. The working folder,
# and any download cut short, go however the script exits. Two runs into
# the same <dest dir> at once share them and can collide; run one at a
# time.
tmp=$dest/.$name.tmp part=
trap 'rm -rf "$tmp"; [ -z "$part" ] || rm -f "$part"' EXIT
trap 'exit 1' HUP INT TERM
fresh
if ! from_microsoft; then
    if [ "$VERSION" = 1.23.2 ]; then
        echo "Microsoft's release archive failed; trying its NuGet package" >&2
        fresh
        from_nuget || exit 1
    else
        echo "Microsoft's release archive failed; trying sidekick v0.17.0's archive" >&2
        fresh
        from_v0170 || exit 1
    fi
fi
mismatches "$tmp/$name" || exit 1
chmod 755 "$tmp/$name/lib/$lib"
rm -rf "$dest/$name"
mv "$tmp/$name" "$dest/$name"
path
