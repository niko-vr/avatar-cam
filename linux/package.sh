#!/bin/sh
# Build a downloadable Linux archive: binary, assets, and a short start script.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
arch=$(uname -m)
name="avatar-cam-${version}-linux-${arch}"
out="$root/target/release"
stage="$out/$name"

if [ ! -f "$root/assets/runtime/libonnxruntime.so" ]; then
  echo "assets/runtime/libonnxruntime.so is missing" >&2
  exit 1
fi

cargo build --release -p avatar-app

rm -rf "$stage"
mkdir -p "$stage/assets"
cp "$root/target/release/avatar-cam" "$stage/avatar-cam"
chmod +x "$stage/avatar-cam"
cp -R "$root/assets/." "$stage/assets/"
# Windows and macOS runtime libraries are not used on Linux.
rm -f "$stage/assets/runtime/"*.dll "$stage/assets/runtime/"*.dylib
cp "$root/linux/avatar-cam.desktop" "$stage/avatar-cam.desktop"
cp "$root/linux/start.sh" "$stage/start.sh"
chmod +x "$stage/start.sh"
cp "$root/README.md" "$stage/README.md"
cp "$root/LICENSE" "$stage/LICENSE"

mkdir -p "$out"
tar -C "$out" -czf "$out/${name}.tar.gz" "$name"
echo "built $out/${name}.tar.gz"
