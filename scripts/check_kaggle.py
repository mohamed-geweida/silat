"""Check that Kaggle credentials work and that the FIW competition data is accessible.

Usage:
    python scripts/check_kaggle.py

Never prints the token or key.
"""
import os
import sys
from pathlib import Path

COMPETITION = "recognizing-faces-in-the-wild"


def credential_source() -> str:
    home = Path.home() / ".kaggle"
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "environment variable KAGGLE_API_TOKEN"
    if (home / "access_token").exists():
        return str(home / "access_token")
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "environment variables KAGGLE_USERNAME / KAGGLE_KEY"
    if (home / "kaggle.json").exists():
        return str(home / "kaggle.json")
    return ""


def main() -> int:
    src = credential_source()
    if not src:
        print("No Kaggle credentials found. Follow docs/KAGGLE_SETUP.md.")
        return 1
    print(f"Credentials found in: {src}")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package is not installed: pip install --upgrade kaggle")
        return 1

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:  # noqa: BLE001
        print(f"Authentication failed: {type(exc).__name__}. Check docs/KAGGLE_SETUP.md.")
        return 1
    print("Authenticated with Kaggle.")

    try:
        files = api.competition_list_files(COMPETITION)
        names = [getattr(f, "name", str(f)) for f in getattr(files, "files", files)]
        print(f"FIW competition files visible ({len(names)}): {', '.join(names[:10])}")
    except Exception as exc:  # noqa: BLE001
        print(
            f"Could not list '{COMPETITION}' files ({type(exc).__name__}). "
            "Join the competition on kaggle.com and accept its rules."
        )
        return 2

    print("All good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
