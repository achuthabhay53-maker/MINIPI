"""`minipi-window`: open minipi in its own terminal window (outside any editor).

It starts in the folder you run it from and uses the plain look by default.
Extra arguments are passed through, e.g. `minipi-window --fancy` for colors.

Windows: a new console window (Windows Terminal if it is your default terminal).
macOS:   a new Terminal.app window.
Linux:   the first of x-terminal-emulator, gnome-terminal, konsole, xterm found.
"""
import os
import shlex
import shutil
import subprocess
import sys

LINUX_TERMINALS = [("x-terminal-emulator", "-e"), ("gnome-terminal", "--"),
                   ("konsole", "-e"), ("xterm", "-e")]


def child_args(extra: list[str]) -> list[str]:
    """Arguments for the minipi process inside the new window."""
    fancy = "--fancy" in extra
    rest = [a for a in extra if a != "--fancy"]
    return ["-m", "minipi.cli", *([] if fancy else ["--plain"]), "--hold-on-error", *rest]


def build_command(platform: str, python: str, cwd: str, extra: list[str],
                  which=shutil.which) -> list[str]:
    args = [python, *child_args(extra)]
    if platform == "win32":
        return args  # started with CREATE_NEW_CONSOLE, see launch()
    if platform == "darwin":
        script = f"cd {shlex.quote(cwd)} && " + " ".join(shlex.quote(a) for a in args)
        script = script.replace("\\", "\\\\").replace('"', '\\"')  # AppleScript string
        return ["osascript", "-e", f'tell application "Terminal" to do script "{script}"',
                "-e", 'tell application "Terminal" to activate']
    for term, flag in LINUX_TERMINALS:
        if which(term):
            return [term, flag, *args]
    raise RuntimeError("no terminal emulator found (tried: "
                       + ", ".join(t for t, _ in LINUX_TERMINALS) + ")")


def launch(extra: list[str] | None = None, popen=subprocess.Popen):
    cwd = os.getcwd()
    cmd = build_command(sys.platform, sys.executable, cwd, extra or [])
    kwargs = {"cwd": cwd}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    return popen(cmd, **kwargs)


def main():
    try:
        launch(sys.argv[1:])
    except Exception as e:
        print(f"minipi-window: could not open a new terminal window: {e}")
        print("You can still run `minipi --plain` in any terminal.")
        raise SystemExit(1)
    print(f"minipi opened in a new window, working in {os.getcwd()}")


if __name__ == "__main__":
    main()
