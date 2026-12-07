"""Extension system.

An extension is a Python file that defines `register(api)`. Through `api` it can:

    api.add_tool(tool, dangerous=False)   # LangChain tool the model can call
    api.add_command("name", fn, "help")   # slash command: fn(arg: str) -> str | None
    api.on_tool_call(fn)                  # fn(name, args) -> str | None; a string blocks the call
    api.add_system_prompt("text")         # extra instructions for the model

Discovery: ~/.minipi/extensions/*.py (global) and ./.minipi/extensions/*.py
(project-local; the CLI asks before loading these because extensions run
arbitrary code with your privileges).
"""
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

GLOBAL_DIR = Path.home() / ".minipi" / "extensions"


def project_dir() -> Path:
    return Path.cwd() / ".minipi" / "extensions"


@dataclass
class Command:
    fn: Callable[[str], str | None]
    help: str = ""


@dataclass
class Registry:
    tools: list = field(default_factory=list)
    dangerous: set = field(default_factory=set)
    commands: dict[str, Command] = field(default_factory=dict)
    tool_call_hooks: list = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    loaded: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    def check_tool_call(self, name: str, args: dict) -> str | None:
        """Return a block message from the first hook that vetoes, else None."""
        for hook in self.tool_call_hooks:
            try:
                msg = hook(name, args)
            except Exception as e:  # a broken hook must not take the agent down
                return f"Blocked: tool_call hook failed ({e})"
            if isinstance(msg, str):
                return msg
        return None


class ExtensionAPI:
    """What an extension's register() receives. Scoped to one extension."""

    def __init__(self, registry: Registry, source: str):
        self._r, self._source = registry, source

    def add_tool(self, tool, dangerous: bool = False):
        if any(t.name == tool.name for t in self._r.tools):
            raise ValueError(f"tool '{tool.name}' already registered")
        self._r.tools.append(tool)
        if dangerous:
            self._r.dangerous.add(tool.name)  # requires human approval

    def add_command(self, name: str, fn: Callable[[str], str | None], help: str = ""):
        name = name.lstrip("/")
        if name in self._r.commands:
            raise ValueError(f"command '/{name}' already registered")
        self._r.commands[name] = Command(fn, help)

    def on_tool_call(self, fn: Callable[[str, dict], str | None]):
        self._r.tool_call_hooks.append(fn)

    def add_system_prompt(self, text: str):
        self._r.prompts.append(text)


def load_extensions(dirs: list[Path], registry: Registry | None = None,
                    reserved_tools: set[str] | None = None) -> Registry:
    """Import every *.py in `dirs` and call its register(api).
    One broken extension is recorded in `registry.errors` and skipped."""
    registry = registry or Registry()
    reserved_tools = reserved_tools or set()
    for d in dirs:
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.py")):
            if path.name.startswith("_"):
                continue
            snapshot = (len(registry.tools), set(registry.dangerous),
                        dict(registry.commands), len(registry.tool_call_hooks),
                        len(registry.prompts))
            try:
                spec = importlib.util.spec_from_file_location(
                    f"minipi_ext_{path.stem}", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if not hasattr(mod, "register"):
                    raise AttributeError("no register(api) function")
                before = len(registry.tools)
                mod.register(ExtensionAPI(registry, str(path)))
                clash = {t.name for t in registry.tools[before:]} & reserved_tools
                if clash:
                    raise ValueError(f"tool name clashes with built-in: {sorted(clash)}")
                registry.loaded.append(str(path))
            except Exception as e:
                # roll back anything this extension half-registered
                (n_tools, dang, cmds, n_hooks, n_prompts) = snapshot
                del registry.tools[n_tools:]
                registry.dangerous = dang
                registry.commands = cmds
                del registry.tool_call_hooks[n_hooks:]
                del registry.prompts[n_prompts:]
                registry.errors[str(path)] = f"{type(e).__name__}: {e}"
    return registry
