import pytest

from minipi.tools import bash, list_files, read_file, write_file, DANGEROUS


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_write_then_read():
    write_file.invoke({"path": "a/b.txt", "content": "hi"})
    assert read_file.invoke({"path": "a/b.txt"}) == "hi"


def test_path_escape_blocked():
    with pytest.raises(ValueError):
        read_file.invoke({"path": "../secret.txt"})
    with pytest.raises(ValueError):
        write_file.invoke({"path": "../../x.txt", "content": "no"})


def test_list_files_glob():
    write_file.invoke({"path": "x.py", "content": ""})
    write_file.invoke({"path": "y.txt", "content": ""})
    assert list_files.invoke({"pattern": "*.py"}) == "x.py"
    assert list_files.invoke({"pattern": "*.md"}) == "(no matches)"


def test_bash_runs_in_workspace(workspace):
    out = bash.invoke({"command": "echo hello"})
    assert out.startswith("exit=0") and "hello" in out


def test_dangerous_set():
    assert DANGEROUS == {"write_file", "edit_file", "bash"}


def test_edit_file_replaces_unique_match():
    from minipi.tools import edit_file
    write_file.invoke({"path": "f.py", "content": "a = 1\nb = 2\n"})
    edit_file.invoke({"path": "f.py", "old_string": "b = 2", "new_string": "b = 3"})
    assert read_file.invoke({"path": "f.py"}) == "a = 1\nb = 3\n"


def test_edit_file_rejects_missing_ambiguous_and_empty():
    from minipi.tools import edit_file
    write_file.invoke({"path": "f.txt", "content": "x\nx\n"})
    for old in ("nope", "x", ""):
        with pytest.raises(ValueError):
            edit_file.invoke({"path": "f.txt", "old_string": old, "new_string": "y"})
    assert read_file.invoke({"path": "f.txt"}) == "x\nx\n"  # untouched


def test_edit_file_blocks_path_escape():
    from minipi.tools import edit_file
    with pytest.raises(ValueError):
        edit_file.invoke({"path": "../x", "old_string": "a", "new_string": "b"})


def test_edit_file_is_approval_gated():
    assert "edit_file" in DANGEROUS


def test_list_files_hides_cache_and_build_noise(workspace):
    for p in ["app.py", "src/util.py", ".pytest_cache/v/x", "pkg/__pycache__/m.cpython-313.pyc",
              "proj.egg-info/PKG-INFO", "node_modules/a/index.js", ".venv/lib/x.py",
              "stray.pyc"]:
        write_file.invoke({"path": p, "content": ""})
    listed = list_files.invoke({}).replace(chr(92), "/").split("\n")  # chr(92) = backslash
    assert listed == ["app.py", "src/util.py"]


def test_list_files_reports_truncation(workspace):
    for i in range(205):
        write_file.invoke({"path": f"f{i:03}.txt", "content": ""})
    out = list_files.invoke({})
    assert "5 more" in out and out.count("\n") == 200
