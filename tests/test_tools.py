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
    assert DANGEROUS == {"write_file", "bash"}
