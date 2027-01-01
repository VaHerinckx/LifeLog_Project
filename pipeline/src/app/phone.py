"""The LifeLog app on the iPhone: until when it works, and what is needed to install it again.

Apps signed with a free Apple ID stop opening 7 days after Apple issued the signature.
"""
import json
import os
import plistlib
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from glob import glob

from src.app.jobs import CODE_ROOT

INSTALL_SCRIPT = os.path.join(os.path.dirname(CODE_ROOT), 'mobile', 'scripts', 'reinstall.command')
XCODE = os.path.expanduser('~/Library/Developer/Xcode')
OLD_IOS_FILES = os.path.join(XCODE, 'iOS DeviceSupport')
SPACE_NEEDED_GB = 4  # a build from scratch; rebuilding after small changes needs far less


def _signature_end(path):
    """Expiry date inside a signing file: a readable plist wrapped in a binary signature."""
    with open(path, 'rb') as f:
        data = f.read()
    start, end = data.find(b'<?xml'), data.find(b'</plist>')
    if start < 0 or end < 0:
        return None
    expires = plistlib.loads(data[start:end + len(b'</plist>')]).get('ExpirationDate')
    return expires and expires.replace(tzinfo=timezone.utc)


def expires_at():
    """When the version last built on this Mac stops working, or None if there is none."""
    builds = glob(os.path.join(XCODE, 'DerivedData', 'LifeLog-*', 'Build', 'Products',
                               '*-iphoneos', 'LifeLog.app', 'embedded.mobileprovision'))
    return _signature_end(max(builds, key=os.path.getmtime)) if builds else None


def connected_iphone():
    """{'developer_mode': bool} for the iPhone connected by cable, or None."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'devices.json')
        try:
            subprocess.run(['xcrun', 'devicectl', 'list', 'devices', '--timeout', '5', '--json-output', path],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            with open(path, encoding='utf-8') as f:
                devices = json.load(f)['result']['devices']
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError):
            return None
    for device in devices:
        link = device['connectionProperties']
        if (device['hardwareProperties'].get('deviceType') == 'iPhone'
                and link.get('transportType') == 'wired' and link.get('tunnelState') != 'unavailable'):
            return {'developer_mode': device['deviceProperties'].get('developerModeStatus') != 'disabled'}
    return None


def overview():
    expires = expires_at()
    return {
        'expires_at': expires and expires.astimezone().strftime('%Y-%m-%d %H:%M'),
        'hours_left': expires and int((expires - datetime.now(timezone.utc)).total_seconds() // 3600),
        'iphone': connected_iphone(),
        'free_gb': round(shutil.disk_usage(os.path.expanduser('~')).free / 1e9, 1),
        'space_needed_gb': SPACE_NEEDED_GB,
        'has_old_ios_files': os.path.isdir(OLD_IOS_FILES),
    }
