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
# Where it comes from: the pinned runtime came from Microsoft's prebuilt
# archives on github.com/microsoft/onnxruntime's releases, until that
# repository started returning 404 on 2026-11-17
# (https://github.com/ironblock/sidekick/issues/223). Until there is a
# maintained official source again, it comes from sidekick's own v0.17.0
# release archives, which bundle the library, its LICENSE and its
# ThirdPartyNotices.txt as release.yml copied them, unmodified and not
# re-signed, out of these sha256-verified upstream archives:
#
#   platform       version  onnxruntime-<platform>-<version>.tgz sha256
#   osx-arm64      1.28.3   c436bd9f47dbce6f6311ccc21de97f829b3c862c09d24aa321958cb72f0a1d32
#   osx-x86_64     1.23.2   d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6
#   linux-x64      1.28.3   db14e4863bd37893fc59729d986ab2a0d043d10b7d44da1913c4982b7e3d009c
#   linux-aarch64  1.28.3   6c6b1ae96d7b0be9f555092857c6a4f2b0b5587a5298d732d9e52e8253038ce7
#
# The osx-arm64 library is byte-identical to the one in a kept copy of its
# upstream archive, and the osx-x86_64 one still carries Microsoft's
# Developer ID signature. The sidekick archive is downloaded once into
# <dest dir> and checked against its pinned sha256 (the GitHub release's
# asset digest) before it is opened, and the extracted library against its
# own pinned sha256, so every build gets the runtime 0.17.0 ships. Every
# later build depends on the v0.17.0 release: never delete or replace its
# assets (re-running its release job would), or this fetch fails closed.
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
# Per platform: the version, sidekick's release target, and the sha256 of
# the sidekick archive and of the library inside it.
case "$platform" in
    osx-arm64) VERSION=1.28.3 target=aarch64-apple-darwin
        archive_sha=9e9a5d26610303a05c5a83c07c83fdb1c453061d3a54791b53e5e51c2f4894f7
        lib_sha=0c8707e83b3389849d03a3264308e905169b94b546f84df6bf662649bd89c3bb ;;
    osx-x86_64) VERSION=1.23.2 target=x86_64-apple-darwin
        archive_sha=feec93a6683696424e737618e441ae288d223af642ee09a58ecfe1d74b93b4c5
        lib_sha=8c9c78de65ea3786f987c0d980e9c1b13a3a5fbc6b3e2965ba05b450e6e4c054 ;;
    linux-x64) VERSION=1.28.3 target=x86_64-unknown-linux-gnu
        archive_sha=105dff5ef2757f876adc5321c259dfe063a08238540e46c6cb23c6f3daf235a0
        lib_sha=5a1ce74e56e8c4b278d5a9e9d12b7192d9f70811084dde9616da4fa1710efc5a ;;
    linux-aarch64) VERSION=1.28.3 target=aarch64-unknown-linux-gnu
        archive_sha=f9d38b4040bc041f8d9833d1e5df65ee9820dce355cf50645ff369f01e081c35
        lib_sha=c17d9c3b522c69594ef2b077d7f27a92ff0635d9df0c68c8997b7cad7bf71c61 ;;
    *) echo "unknown platform $platform" >&2; exit 1 ;;
esac
case "$platform" in
    osx-*) lib=libonnxruntime.$VERSION.dylib bundled=libonnxruntime.dylib ;;
    *) lib=libonnxruntime.so.$VERSION bundled=libonnxruntime.so ;;
esac

check() {
    if command -v sha256sum >/dev/null; then
        got=$(sha256sum "$1" | cut -d' ' -f1)
    else
        got=$(shasum -a 256 "$1" | cut -d' ' -f1)
    fi
    if [ "$got" != "$2" ]; then
        echo "$1: sha256 $got, expected $2" >&2
        exit 1
    fi
}

tag=v0.17.0
release=sidekick-$tag-$target
name=onnxruntime-$platform-$VERSION
archive=$dest/$release.tar.gz
mkdir -p "$dest"
if [ ! -f "$archive" ]; then
    curl -fsSL --retry 3 -o "$archive.part" "https://github.com/ironblock/sidekick/releases/download/$tag/$release.tar.gz"
    mv "$archive.part" "$archive"
fi
check "$archive" "$archive_sha"
# Extract beside, then move into place, so an interrupted run never leaves a
# half-extracted directory that looks finished.
if [ ! -d "$dest/$name" ]; then
    tmp=$dest/.$name.tmp
    rm -rf "$tmp"
    mkdir -p "$tmp/$name/lib"
    tar -xzf "$archive" -C "$tmp" "$release/$bundled" \
        "$release/ONNXRUNTIME_LICENSE" "$release/ONNXRUNTIME_THIRD_PARTY_NOTICES.txt"
    mv "$tmp/$release/$bundled" "$tmp/$name/lib/$lib"
    mv "$tmp/$release/ONNXRUNTIME_LICENSE" "$tmp/$name/LICENSE"
    mv "$tmp/$release/ONNXRUNTIME_THIRD_PARTY_NOTICES.txt" "$tmp/$name/ThirdPartyNotices.txt"
    mv "$tmp/$name" "$dest/$name"
    rm -rf "$tmp"
fi
check "$dest/$name/lib/$lib" "$lib_sha"
echo "$(cd "$dest/$name/lib" && pwd)/$lib"
