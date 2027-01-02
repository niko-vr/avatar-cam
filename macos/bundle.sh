#!/bin/sh
# Build Avatar Cam.app for Apple Silicon.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
cargo build --release -p avatar-app
app="$root/target/release/Avatar Cam.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$root/target/release/avatar-cam" "$app/Contents/MacOS/avatar-cam"
cp "$root/macos/Info.plist" "$app/Contents/Info.plist"
cp -R "$root/assets" "$app/Contents/Resources/assets"
# Drop the Windows and Linux runtimes from the Mac bundle.
rm -f "$app/Contents/Resources/assets/runtime/"*.dll "$app/Contents/Resources/assets/runtime/"*.so
if command -v sips >/dev/null && command -v iconutil >/dev/null; then
  iconset="$root/target/release/AppIcon.iconset"
  rm -rf "$iconset"
  mkdir -p "$iconset"
  for size in 16 32 128 256 512; do
    sips -z "$size" "$size" "$root/assets/icon.png" --out "$iconset/icon_${size}x${size}.png" >/dev/null
    double=$((size * 2))
    sips -z "$double" "$double" "$root/assets/icon.png" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
  done
  iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
  rm -rf "$iconset"
fi
echo "built $app"
