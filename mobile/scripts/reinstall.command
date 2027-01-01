#!/bin/zsh
# Builds the app, renews its 7-day signature if needed, and installs it on the
# iPhone connected by cable. Started by the control panel ("Phone app" tab), or
# by double-clicking this file.
#
# Not `npm run ios:release`: once the project has a team, Expo leaves out
# -allowProvisioningUpdates, so Xcode may not replace an expired signature.

cd "$(dirname "$0")/.." || exit 1
LOG="${TMPDIR:-/tmp}/lifelog_install.log"
DEVICES="$(mktemp)"
BUNDLE_ID="com.anonymous.lifelog-mobile"

finish() {
  rm -f "$DEVICES"
  [[ -t 0 ]] && read -k 1 "?Press any key to close this window..."
  exit "$1"
}
fail() { print "\n❌ $1"; finish 1; }

pgrep -x xcodebuild >/dev/null && fail "Xcode is already building something. Wait until it is done, then try again."

xcrun devicectl list devices --timeout 10 --json-output "$DEVICES" >/dev/null 2>&1
UDID=$(/usr/bin/python3 - "$DEVICES" <<'PY'
import json, sys
try:
    devices = json.load(open(sys.argv[1]))['result']['devices']
except (OSError, ValueError, KeyError):
    devices = []
for d in devices:
    link = d['connectionProperties']
    if (d['hardwareProperties'].get('deviceType') == 'iPhone' and link.get('transportType') == 'wired'
            and link.get('tunnelState') != 'unavailable'):
        print(d['hardwareProperties']['udid'])
        break
PY
)
[[ -n "$UDID" ]] || fail "No iPhone found. Connect it by cable, unlock it, tap Trust if it asks, then try again."

BUILD=(-workspace ios/LifeLog.xcworkspace -scheme LifeLog -configuration Release -destination "id=$UDID")

print "🚀 Building LifeLog. This takes a few minutes; keep the iPhone connected and unlocked."
print "   If macOS asks for your password to use a key, type it and choose Always Allow."
if ! xcodebuild "${BUILD[@]}" -allowProvisioningUpdates build >"$LOG" 2>&1; then
  print "\nWhat Xcode said:"
  grep -E "error:|No space left|Undefined symbols" "$LOG" | sort -u | head -8
  print "Full log: $LOG"
  if grep -q "No space left" "$LOG"; then fail "Your Mac is full. Free up some space, then try again."
  elif grep -qE "No Accounts|No signing certificate|session has expired|Unable to log in" "$LOG"; then
    fail "Xcode is signed out. Open Xcode > Settings > Accounts, sign in with your Apple ID, then try again."
  elif grep -q "Developer Mode" "$LOG"; then
    fail "Turn on Developer Mode on the iPhone: Settings > Privacy & Security > Developer Mode."
  else fail "The build failed."; fi
fi

APP="$(xcodebuild "${BUILD[@]}" -showBuildSettings 2>/dev/null | awk -F' = ' '$1 ~ /^ *TARGET_BUILD_DIR$/ {print $2; exit}')/LifeLog.app"
[[ -d "$APP" ]] || fail "The app was built, but it could not be found at $APP"

print "📲 Installing on the iPhone..."
xcrun devicectl device install app --device "$UDID" "$APP" >>"$LOG" 2>&1 || {
  tail -5 "$LOG"
  fail "The app was built but not installed. Unlock the iPhone, check the cable, then try again."
}

print "\n✅ Installed."
xcrun devicectl device process launch --device "$UDID" "$BUNDLE_ID" >>"$LOG" 2>&1 ||
  print "⚠️  It did not open by itself. Open LifeLog on the iPhone. If it says Untrusted Developer:\n   Settings > General > VPN & Device Management > your Apple ID > Trust."
finish 0
