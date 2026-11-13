import pytest

from ravi.local.source_provenance import capture_wrapper_source, verify_wrapper_source


def source(tmp_path):
    root = tmp_path / "repo"
    (root / "ravi/local").mkdir(parents=True)
    (root / "ravi/local/worker.py").write_text("version = 1\n")
    return root


def test_captured_source_is_preserved_and_changed_execution_is_rejected(tmp_path):
    root = source(tmp_path)
    archive = tmp_path / "archive"
    receipt = capture_wrapper_source(root, archive)
    verify_wrapper_source(receipt, root)
    (root / "ravi/local/worker.py").write_text("version = 2\n")
    assert (archive / "ravi/local/worker.py").read_text() == "version = 1\n"
    with pytest.raises(ValueError, match="changed after"):
        verify_wrapper_source(receipt, root)


def test_source_additions_and_wrong_execution_root_are_rejected(tmp_path):
    root = source(tmp_path)
    receipt = capture_wrapper_source(root, tmp_path / "archive")
    with pytest.raises(ValueError, match="source root"):
        verify_wrapper_source(receipt, tmp_path)
    (root / "ravi/local/helper.py").write_text("new = True\n")
    with pytest.raises(ValueError, match="file set"):
        verify_wrapper_source(receipt, root)


def test_legacy_source_is_not_retroactively_certified(tmp_path):
    root = source(tmp_path)
    with pytest.raises(ValueError, match="lacks source provenance"):
        verify_wrapper_source(None, root)
