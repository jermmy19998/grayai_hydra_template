import os
import sys

import pytest

from src import eval as eval_entry
from src import train as train_entry
from src.utils import runtime


@pytest.mark.parametrize("entry", [train_entry, eval_entry])
@pytest.mark.parametrize("rank", ["0", "1"])
def test_env_before_composition(tmp_path, monkeypatch, capsys, caplog, rank, entry):
    (tmp_path / ".project-root").touch()
    (tmp_path / ".env").write_text("TEST_NEW=private-test-value\nTEST_EXISTING=ignored\n")
    monkeypatch.setattr(runtime, "__file__", str(tmp_path / "src/utils/runtime.py"))
    monkeypatch.setattr(sys, "argv", ["train.py"])
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("TEST_EXISTING", "keep")
    monkeypatch.setenv("TEST_NEW", "")
    monkeypatch.delenv("TEST_NEW")
    caplog.set_level("INFO", logger="grayai.env")
    monkeypatch.setattr(entry, "_main", lambda: os.environ["TEST_NEW"])
    assert entry.main() == "private-test-value"
    assert os.environ["TEST_EXISTING"] == "keep"
    out, err = capsys.readouterr()
    output = out + err + caplog.text
    assert "private-test-value" not in output
    assert ("🌎" in output) == (rank == "0")
