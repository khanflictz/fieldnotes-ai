#!/bin/zsh
# Builds "build/Fieldnotes AI.app". Models and native helpers are never bundled; see scripts/fetch_assets.py and the README.
#   PYTHON       Python 3.12 to use            (default: python3.12)
#   SIGN_ID      code signing identity         (default: "-", which signs for this Mac only)
#   NUMPY_FROM   folder that already holds numpy, for offline builds
set -eu
cd "$(dirname "$0")"
A="build/Fieldnotes AI.app"; R=$A/Contents/Resources
PYTHON=${PYTHON:-python3.12}; SIGN_ID=${SIGN_ID:--}
rm -rf build; mkdir -p "$A/Contents/MacOS" "$R/engine" "$R/lib"
cp app/Info.plist "$A/Contents/"; cp engine/*.py "$R/engine/"
for f in vad.npz countries.geojson; do
  if [ -f assets/$f ]; then cp assets/$f "$R/"; else echo "Note: assets/$f is missing. Run: $PYTHON scripts/fetch_assets.py"; fi
done
if [ -n "${NUMPY_FROM:-}" ]; then cp -R "$NUMPY_FROM"/numpy "$NUMPY_FROM"/numpy-*.dist-info "$R/lib/"
else "$PYTHON" -m pip install --quiet --disable-pip-version-check --only-binary=:all: --target "$R/lib" -r requirements.txt; fi
rm -rf "$R/lib/bin"  # numpy's command line helpers, which hold this Mac's paths and are never used
swiftc ${=SWIFT_FLAGS:--O} -parse-as-library -swift-version 5 -target arm64-apple-macosx15.0 app/*.swift -o "$A/Contents/MacOS/Fieldnotes"
find "$R/lib" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | xargs -0 codesign --force --sign "$SIGN_ID" 2>/dev/null
codesign --force --sign "$SIGN_ID" "$A"
codesign --verify --strict "$A" && echo "Built $A"
