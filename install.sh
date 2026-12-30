#!/bin/zsh
# Puts the built app in your home Applications folder. The catalog lives elsewhere and is not touched.
set -eu
cd "$(dirname "$0")"; A="$HOME/Applications/Fieldnotes AI.app"; ID=io.github.khanflictz.fieldnotes
[ -d "build/Fieldnotes AI.app" ] || { echo "Run ./build.sh first."; exit 1; }
osascript -e "if application id \"$ID\" is running then tell application id \"$ID\" to quit" 2>/dev/null || true
for i in {1..30}; do pgrep -f "$A/Contents/MacOS/Fieldnotes" >/dev/null || break; sleep 0.5; done
mkdir -p "$HOME/Applications"; rm -rf "$A.new"; cp -cR "build/Fieldnotes AI.app" "$A.new"; rm -rf "$A"; mv "$A.new" "$A"
codesign --verify --strict "$A"; echo "Installed $A"
