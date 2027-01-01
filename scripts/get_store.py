"""Download the fake store (tau2-bench) into external/tau2-bench.

Run once after cloning this repo:

    uv run --no-project scripts/get_store.py

Only the code and the retail data are downloaded, about 45 MB instead of 446 MB.
"""
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/sierra-research/tau2-bench"
VERSION = "v2.0.0"
# The exact commit behind VERSION. Checked below, because a version tag can be moved.
COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
FOLDERS = ["src/tau2", "data/tau2/domains/retail"]
TARGET = Path(__file__).resolve().parents[1] / "external" / "tau2-bench"


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE, text=True)
    return result.stdout.strip()


def main() -> None:
    if not TARGET.exists():
        print(f"Downloading tau2-bench {VERSION}...")
        git("-c", "advice.detachedHead=false", "clone", "--quiet", "--depth=1",
            f"--branch={VERSION}", "--filter=blob:none", "--sparse", URL, str(TARGET))
        git("-C", str(TARGET), "sparse-checkout", "set", "--cone", *FOLDERS)

    found = git("-C", str(TARGET), "rev-parse", "HEAD")
    complete = all((TARGET / folder).is_dir() for folder in FOLDERS)
    if found != COMMIT or not complete:
        sys.exit(f"{TARGET} is not a complete copy of {VERSION}. Delete it and run this again.")
    print(f"The store is ready in {TARGET}")


if __name__ == "__main__":
    main()
