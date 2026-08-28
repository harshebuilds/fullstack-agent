import os

SANDBOX_ROOT = os.path.abspath(r"C:\Prem\Coding\Python proj\Workspace")

# Make sure the sandbox folder exists at all
os.makedirs(SANDBOX_ROOT, exist_ok=True)


def resolve_safe_path(relative_path: str) -> str:
    """
    Takes a relative path (given by the model) and turns it into a full path,
    guaranteed to stay inside SANDBOX_ROOT. Raises an error if the model
    tries to escape the sandbox (e.g. with '..' tricks).
    """
    # Join sandbox root with whatever path the model gave
    candidate = os.path.abspath(os.path.join(SANDBOX_ROOT, relative_path))

    # Check the resolved path is STILL inside the sandbox folder
    if not candidate.startswith(SANDBOX_ROOT):
        raise ValueError(
            f"BLOCKED: path '{relative_path}' resolves outside the sandbox folder. Not allowed."
        )

    return candidate

import subprocess
from langchain_core.tools import tool


@tool
def write_file(relative_path: str, content: str) -> str:
    """Write content to a file inside the project sandbox. Use relative paths like 'backend/main.py'. Creates parent folders automatically if needed."""
    try:
        full_path = resolve_safe_path(relative_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} chars to {relative_path}"
    except ValueError as e:
        return str(e)


@tool
def read_file(relative_path: str) -> str:
    """Read a file's content from inside the project sandbox. Use relative paths like 'backend/main.py'."""
    try:
        full_path = resolve_safe_path(relative_path)
        with open(full_path, "r", encoding="utf-8") as f:
            return f.read()
    except ValueError as e:
        return str(e)
    except FileNotFoundError:
        return f"Error: {relative_path} not found"


@tool
def list_files(relative_path: str = ".") -> str:
    """List files and folders inside a directory in the project sandbox. Use '.' for the sandbox root."""
    try:
        full_path = resolve_safe_path(relative_path)
        if not os.path.exists(full_path):
            return f"Error: {relative_path} does not exist"
        items = os.listdir(full_path)
        return "\n".join(items) if items else "(empty directory)"
    except ValueError as e:
        return str(e)


@tool
def run_shell_command(command: str) -> str:
    """Run a shell command inside the project sandbox folder (e.g. 'pip install fastapi', 'python backend/main.py'). Returns stdout, stderr, and exit code. Has a 30 second timeout."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=SANDBOX_ROOT,     # <-- KEY: command always runs FROM inside the sandbox
            capture_output=True,
            text=True,
            timeout=30
        )
        output = f"STDOUT:\n{result.stdout}"
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"
        output += f"\nExit code: {result.returncode}"
        return output
    except subprocess.TimeoutExpired:
        return "ERROR: Command took too long (over 30 seconds). It may need to run in the background instead, or there's an infinite loop."