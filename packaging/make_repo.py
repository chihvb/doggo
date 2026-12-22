"""Copy what belongs on GitHub into a clean folder:  python packaging/make_repo.py FOLDER

Only what is on the list below is copied, and the result is searched for keys and personal data. Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_app import ROOT, private_parts, secrets_of  # noqa: E402

WANTED = ("*.py", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "SECURITY.md", ".gitignore", ".env.example", "requirements.txt",
          "mcp_servers.example.json", "Start_Doggo.vbs", "tests/*.py", "packaging/*.py", "packaging/Doggo.spec", "packaging/Doggo.iss",
          "chrome_extension/*", "assets/doggo_icon.ico", "assets/dog_avatar/*.png", "docs/*.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Make a clean folder for GitHub.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--env", type=Path, default=ROOT / ".env", help="your .env file, to make sure none of its keys is copied")
    args = parser.parse_args()
    if args.folder.exists() and any(p.name != ".git" for p in args.folder.iterdir()):
        print(f"{args.folder} is not empty. Choose a new folder.")
        return 1
    secrets, problems, count = secrets_of(args.env), [], 0
    for pattern in WANTED:
        found = [p for p in ROOT.glob(pattern) if p.is_file()]
        if not found:
            problems.append(f"{pattern}: missing")
        for p in found:
            name = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            problems += private_parts(name, data, secrets)
            for mail in set(re.findall(rb"[\w.+-]+@(?:gmail|outlook|hotmail|yahoo|proton)[\w.]+", data)):
                problems.append(f"{name}: an e-mail address ({mail[:2].decode()}...)")
            target = args.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            count += 1
    if problems:
        print("Not ready:\n  " + "\n  ".join(problems))
        return 1
    print(f"{count} files in {args.folder}, searched for keys (also your own {len(secrets)}), your folder's path and e-mail addresses: nothing private.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
