"""Generate a per-user macOS launchd job for this checkout."""
import os
import plistlib
import shutil
import subprocess
from pathlib import Path

from model_config import PROJECT_ROOT


LABEL = "local.ufcprediction.weekly"
AGENT = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def job():
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Install Docker Desktop before scheduling the updater.")

    log = Path.home() / "Library" / "Logs" / f"{LABEL}.log"
    python = PROJECT_ROOT / ".venv" / "bin" / "python"
    if not python.is_file():
        raise RuntimeError("Create the project's .venv first.")

    return {
        "Label": LABEL,
        "WorkingDirectory": str(PROJECT_ROOT),
        "ProgramArguments": [str(python), "-m", "ingestion.weekly"],
        "EnvironmentVariables": {"PATH": f"/usr/bin:/bin:/usr/sbin:/sbin:{Path(docker).parent}"},
        "StartCalendarInterval": {"Weekday": 6, "Hour": 23, "Minute": 55},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }


def install():
    domain = f"gui/{os.getuid()}"
    config = job()
    AGENT.parent.mkdir(parents=True, exist_ok=True)
    if AGENT.exists() and plistlib.loads(AGENT.read_bytes()) != config:
        raise RuntimeError(f"Refusing to overwrite a different job at {AGENT}")

    if not AGENT.exists():
        with AGENT.open("xb") as stream:
            plistlib.dump(config, stream)
    subprocess.run(["plutil", "-lint", str(AGENT)], check=True)
    status = subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True)
    if status.returncode:
        subprocess.run(["launchctl", "bootstrap", domain, str(AGENT)], check=True)
    print(f"Registered {LABEL} for Saturdays at 23:55 local time")


if __name__ == "__main__":
    install()
