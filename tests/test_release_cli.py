"""Check public test numbering and each filter command's routing."""
import sys
from pathlib import Path

import numpy as np
import pytest

import main_filter
from dataset_index import test_path as trajectory


@pytest.mark.parametrize("number, prefix", [(1, "025"), (2, "028"), (3, "029"), (4, "030")])
def test_numbered_trajectory(number, prefix):
    path = trajectory(number)
    assert path.parent.name == "test"
    assert path.name == f"{prefix}_demo__segment_001.csv"


@pytest.mark.parametrize("method", ["daio", "no_rpm", "deepvl", "airio"])
def test_replay_command(method, monkeypatch, tmp_path):
    calls = []

    def replay(path, *options):
        calls.append((path, options))
        return np.zeros((1, 11))

    handler = "daio" if method == "no_rpm" else method
    monkeypatch.setattr(main_filter, handler, replay)
    target = tmp_path / "replay.csv"
    monkeypatch.setattr(sys, "argv", ["main_filter.py", "--test", "2", "--method", method, "--output", str(target)])
    main_filter.main()
    expected = (method, "cpu", None) if handler == "daio" else (("cpu", None) if method == "airio" else ("cpu",))
    assert calls == [(trajectory(2), expected)]
    assert len(target.read_text().splitlines()) == 2
