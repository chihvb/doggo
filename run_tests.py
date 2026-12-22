"""Run all tests in parallel processes: python run_tests.py

The slower files get their own process; the quick ones share one, since startup is their main cost.
"""

import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Bare module names, because an installed package named "tests" can shadow this folder.
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "tests"), str(ROOT)])}
SLOW = ["test_v20_accuracy", "test_general_agent_v21", "test_safety_gate", "test_exam", "test_v17_frontier", "test_v19_ecosystem",
        "test_programs", "test_practice", "test_learning", "test_dog", "test_app"]


def run(names):
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-m", "unittest", *names], cwd=ROOT, env=ENV,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    return names, p.returncode, p.stderr, time.monotonic() - t0


if __name__ == "__main__":
    found = {f.stem for f in (ROOT / "tests").glob("test_*.py")}
    slow = [n for n in SLOW if n in found]
    # The slowest file is split in two; its tests are independent of each other.
    src = (ROOT / "tests" / "test_v20_accuracy.py").read_text(encoding="utf-8")
    cls = re.findall(r"^class (\w+)\(", src, re.M)
    v20 = [f"test_v20_accuracy.{cls[0]}.{t}" for t in re.findall(r"^    def (test_\w+)", src, re.M)] if len(cls) == 1 else []
    if v20:
        slow.remove("test_v20_accuracy")
    groups = [v20[::2], v20[1::2]] if v20 else []
    quick = sorted(found - set(SLOW))
    groups += [[n] for n in slow] + [quick[::2], quick[1::2]]
    workers = max(2, min(len(groups), (os.cpu_count() or 4) // 2))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run, groups))
    total = 0
    for names, code, err, sec in results:
        ran = next((x for x in err.splitlines() if x.startswith("Ran ")), "Ran 0")
        total += int(ran.split()[1])
        label = names[0] if len(names) == 1 else names[0].split(".")[0] + " (half)" if "." in names[0] else f"{len(names)} quick files"
        print(f"{'ok  ' if code == 0 else 'FAIL'} {label:28s} {ran.split(' in ')[0]:14s} {sec:5.1f}s")
        if code:
            print(err[-3000:])
    print(f"{total} tests from {len(found)} files")
    sys.exit(any(r[1] for r in results))
