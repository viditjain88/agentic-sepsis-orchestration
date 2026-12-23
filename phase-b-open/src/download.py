"""Concurrent download of PhysioNet Challenge 2019 training .psv files.

Source of record: https://physionet.org/files/challenge-2019/1.0.0/training/
Fetched via PhysioNet's public S3 mirror (physionet-open) with keep-alive
sessions; identical paths. Existing files are skipped (resumable).
"""
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training"
INDEX = "https://physionet.org/files/challenge-2019/1.0.0/training"
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SETS = ("training_setA", "training_setB")  # 20,336 + 20,000; IDs not contiguous in A
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def fetch(job):
    s, name = job
    dest = os.path.join(DATA, s, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 100:
        return True
    for _ in range(4):
        try:
            r = session().get(f"{BASE}/{s}/{name}", timeout=30)
            if r.status_code == 200 and len(r.content) > 100:
                with open(dest, "wb") as f:
                    f.write(r.content)
                return True
        except Exception:
            pass
    return False


def main():
    jobs = []
    for s in SETS:
        os.makedirs(os.path.join(DATA, s), exist_ok=True)
        html = requests.get(f"{INDEX}/{s}/", timeout=120).text
        names = sorted(set(re.findall(r"p\d+\.psv", html)))
        print(s, len(names), "files listed")
        jobs += [(s, n) for n in names]
    done = fail = 0
    with ThreadPoolExecutor(max_workers=128) as ex:
        for ok in ex.map(fetch, jobs, chunksize=64):
            done += ok
            fail += not ok
            if (done + fail) % 5000 == 0:
                print(f"{done + fail}/{len(jobs)} ok={done} fail={fail}",
                      flush=True)
    print(f"DONE ok={done} fail={fail} total={len(jobs)}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
