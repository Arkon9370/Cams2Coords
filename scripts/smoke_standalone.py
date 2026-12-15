"""Verify a frozen executable without starting model downloads."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen


def check_default_launch(executable: Path, environment: dict[str, str], directory: Path, device: str):
    log = directory / "startup.log"
    with log.open("w", encoding="utf-8") as output:
        server = subprocess.Popen(
            [str(executable), "--device", "auto", "--no-browser", "--port", "0"],
            stdout=output, stderr=subprocess.STDOUT, env=environment, cwd=directory,
        )
        try:
            deadline = time.monotonic() + 90
            while server.poll() is None and time.monotonic() < deadline:
                contents = log.read_text(encoding="utf-8", errors="replace")
                url = re.search(r"http://127\.0\.0\.1:\d+", contents)
                if url:
                    try:
                        with urlopen(url[0] + "/health", timeout=2) as response:
                            health = json.load(response)
                    except OSError:
                        pass
                    else:
                        if health != {"status": "ok"} or f"Device: {device} " not in contents:
                            raise RuntimeError(f"Unexpected startup status:\n{contents}")
                        print(f"Standalone auto mode started and selected {device}.")
                        return
                time.sleep(0.2)
            raise RuntimeError(f"Standalone launcher failed to start:\n{log.read_text(errors='replace')}")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="Expected auto-selected device.")
    parser.add_argument("--expected-version", help="Check the executable reports this build version.")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    with TemporaryDirectory(prefix="cam2coords-smoke-") as temp:
        environment = os.environ.copy()
        environment.update(HF_HUB_OFFLINE="1", XDG_DATA_HOME=temp, LOCALAPPDATA=temp)
        version = subprocess.run(
            [str(executable), "--version"], env=environment, cwd=temp, check=True,
            timeout=30, stdout=subprocess.PIPE, text=True,
        ).stdout.strip()
        if args.expected_version is not None and version != f"Cam2Coords {args.expected_version}":
            raise RuntimeError(f"Unexpected executable version: {version!r}")
        print(version, flush=True)
        subprocess.run(
            [str(executable), "--selftest", "--device", "cpu", "--no-browser"],
            env=environment, cwd=temp, check=True, timeout=180,
        )
        check_default_launch(executable, environment, Path(temp), args.device)


if __name__ == "__main__":
    main()
