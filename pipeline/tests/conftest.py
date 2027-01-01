import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Empty working folder and Downloads, so tests never touch real data."""
    downloads = tmp_path / 'Downloads'
    downloads.mkdir()
    (tmp_path / 'files' / 'exports').mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('LIFELOG_DOWNLOADS', str(downloads))
    return tmp_path
