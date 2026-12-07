"""Eval tasks. Each task: seed files, a prompt, and a programmatic check."""
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Task:
    name: str
    prompt: str
    check: Callable[[Path], bool]
    files: dict[str, str] = field(default_factory=dict)


def _py(cwd: Path, code: str) -> str:
    r = subprocess.run([sys.executable, "-c", code], cwd=cwd,
                       capture_output=True, text=True, timeout=20)
    return r.stdout.strip() if r.returncode == 0 else ""


def _read(cwd: Path, name: str) -> str:
    p = cwd / name
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


TASKS = [
    Task("hello_script",
         "Create hello.py that prints exactly: Hello, minipi",
         lambda d: _py(d, "import runpy; runpy.run_path('hello.py')") == "Hello, minipi"),
    Task("fizzbuzz_function",
         "Create fizz.py with a function fizzbuzz(n) returning 'Fizz' for multiples of 3, "
         "'Buzz' for 5, 'FizzBuzz' for 15, otherwise str(n).",
         lambda d: _py(d, "from fizz import fizzbuzz as f; "
                          "print(f(3), f(5), f(15), f(7))") == "Fizz Buzz FizzBuzz 7"),
    Task("fix_bug",
         "calc.py has a bug: add() gives wrong results. Fix it without changing its name.",
         lambda d: _py(d, "from calc import add; print(add(2, 3))") == "5",
         files={"calc.py": "def add(a, b):\n    return a - b\n"}),
    Task("sum_numbers",
         "Read numbers.txt (one integer per line) and write their sum to answer.txt.",
         lambda d: _read(d, "answer.txt") == "60",
         files={"numbers.txt": "10\n20\n30\n"}),
    Task("count_py_files",
         "Count the .py files in this workspace and write just the number to count.txt.",
         lambda d: _read(d, "count.txt") == "3",
         files={"a.py": "", "b.py": "", "sub/c.py": "", "notes.txt": ""}),
    Task("rename_function",
         "In util.py rename the function old_name to new_name everywhere in the file.",
         lambda d: "old_name" not in _read(d, "util.py")
         and _py(d, "from util import new_name; print(new_name())") == "42",
         files={"util.py": "def old_name():\n    return 42\n\n"
                           "def helper():\n    return old_name() + 1\n"}),
    Task("run_and_report",
         "Run `python script.py` and write its output (just the output) to result.txt.",
         lambda d: _read(d, "result.txt") == "7",
         files={"script.py": "print(3 + 4)\n"}),
    Task("add_docstrings",
         "Add a one-line docstring to every function in mod.py. Do not change behavior.",
         lambda d: _py(d, "import mod; "
                          "print(all(f.__doc__ for f in (mod.a, mod.b)), mod.a(1), mod.b(2))")
         == "True 2 4",
         files={"mod.py": "def a(x):\n    return x + 1\n\ndef b(x):\n    return x * 2\n"}),
]
