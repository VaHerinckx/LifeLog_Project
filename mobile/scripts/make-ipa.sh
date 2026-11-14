#!/bin/bash
# Builds an unsigned Release IPA for AltStore installation.
#
# AltStore re-signs whatever it installs with the free Apple ID, so the build
# skips code signing entirely — no cert, no provisioning profile, no cable.
# Output: mobile/LifeLog.ipa (drag into AltStore, or AirDrop to the phone and
# open with AltStore).
set -euo pipefail

cd "$(dirname "$0")/.."

echo "▸ Building Release .app (unsigned)…"
xcodebuild \
  -workspace ios/LifeLog.xcworkspace \
  -scheme LifeLog \
  -configuration Release \
  -sdk iphoneos \
  -derivedDataPath ios/build \
  CODE_SIGNING_ALLOWED=NO \
  CODE_SIGNING_REQUIRED=NO \
  build

APP_PATH="ios/build/Build/Products/Release-iphoneos/LifeLog.app"
if [ ! -d "$APP_PATH" ]; then
  echo "✗ Build product not found at $APP_PATH" >&2
  exit 1
fi

echo "▸ Packaging LifeLog.ipa…"
rm -rf .ipa-staging LifeLog.ipa
mkdir -p .ipa-staging/Payload
cp -R "$APP_PATH" .ipa-staging/Payload/
(cd .ipa-staging && zip -qry ../LifeLog.ipa Payload)
rm -rf .ipa-staging

echo "✓ Created $(pwd)/LifeLog.ipa — install it via AltStore."
