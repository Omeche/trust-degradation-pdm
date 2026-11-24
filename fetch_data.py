"""Download the 13 PRONOSTIA (FEMTO-ST) bearings used in the paper (about 1.5 GB, 21,143 CSV files).

Source: the IEEE PHM 2012 challenge data, mirrored at
https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset
(also distributed by the NASA Prognostics Data Repository as "FEMTO Bearing Data Set").
Files listed in data_files.txt are saved under data/, keeping the original folder layout.
Re-running skips files that are already present.

Usage:  python fetch_data.py [--workers 32]
"""
import argparse, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://raw.githubusercontent.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/master/"


def fetch(rel, out_dir, retries=5):
    dst = os.path.join(out_dir, rel)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for i in range(retries):
        try:
            with urllib.request.urlopen(BASE + rel, timeout=60) as r:
                data = r.read()
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
            return True
        except Exception:
            time.sleep(1 + 2 * i)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit", type=int, default=0, help="download only the first N files (for testing)")
    a = ap.parse_args()
    files = [l.strip() for l in open("data_files.txt") if l.strip()]
    if a.limit:
        files = files[:a.limit]
    failed, done = [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, f, a.out): f for f in files}
        for fu in as_completed(futs):
            done += 1
            if not fu.result():
                failed.append(futs[fu])
            if done % 1000 == 0 or done == len(files):
                print(f"{done}/{len(files)} files", flush=True)
    if failed:
        print(f"{len(failed)} files failed; run the script again to retry:", *failed[:10], sep="\n  ")
        sys.exit(1)
    print("All files downloaded to", a.out)
