"""
10_runs.py - look after the saved runs shown in the website's run switcher.

    python scripts/10_runs.py                      list saved runs
    python scripts/10_runs.py name 2 "22 cities, tertiary"
                                                   give run 2 a short name (shown on its tab)
    python scripts/10_runs.py note 2 "First run with 22 training cities."
                                                   add a sentence shown at the top of run 2's page
    python scripts/10_runs.py save                 save the results on disk now (normally automatic)
    python scripts/10_runs.py save --force         same, but skip the file-age checks
                                                   (use if file dates were changed by copying folders)
    python scripts/10_runs.py delete 3 --yes       remove run 3 for good

After any change, the site rebuilds by itself if 09_serve_site.py is running;
otherwise run 08_build_site.py.
"""
from pathlib import Path
import argparse
import json
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_history as H


def find(n: int) -> dict:
    run = next((r for r in H.list_runs() if r["number"] == n), None)
    if run is None:
        sys.exit(f"no run {n}. Saved runs: {[r['number'] for r in H.list_runs()] or 'none'}")
    return run


def save_meta(run: dict):
    (run["dir"] / "run.json").write_text(json.dumps({k: v for k, v in run.items() if k != "dir"}, indent=2),
                                         encoding="utf-8")
    # touch a watched file so a running 09_serve_site.py rebuilds
    (H.HIST_DIR / "changed.txt").write_text(run["dir"].name, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("name"); p.add_argument("n", type=int); p.add_argument("text")
    p = sub.add_parser("note"); p.add_argument("n", type=int); p.add_argument("text")
    p = sub.add_parser("save"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("delete"); p.add_argument("n", type=int); p.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    if a.cmd in (None, "list"):
        runs = H.list_runs()
        if not runs:
            print("no saved runs yet - they are saved automatically after 05_eval.py finishes")
        for r in runs:
            print(f"{r['number']:>3}  {r['label']:<28} saved {r['created'][:16].replace('T', ' ')}"
                  f"  updated {r['updated'][:16].replace('T', ' ')}  {r.get('note', '')}")
    elif a.cmd == "name":
        r = find(a.n); r["label"] = a.text.strip() or f"Run {a.n}"; save_meta(r); print(f"run {a.n} is now '{r['label']}'")
    elif a.cmd == "note":
        r = find(a.n); r["note"] = a.text.strip(); save_meta(r); print(f"note saved for run {a.n}")
    elif a.cmd == "save":
        r = H.sync(force=a.force)
        print("nothing to save: needs models/train_summary.json and a newer predictions/metrics_summary.json"
              if r is None else f"{r['label']} is up to date ({r['dir']})")
    elif a.cmd == "delete":
        r = find(a.n)
        if not a.yes:
            sys.exit(f"this deletes {r['dir']} for good. Repeat with --yes to do it.")
        shutil.rmtree(r["dir"])
        dk = H.HIST_DIR / "deleted_keys.json"        # so the same results are not saved again
        keys = json.loads(dk.read_text(encoding="utf-8")) if dk.exists() else []
        dk.write_text(json.dumps(sorted(set(keys) | {r["key"]})), encoding="utf-8")
        used = set()
        for other in H.list_runs():
            j = json.loads((other["dir"] / "images.json").read_text(encoding="utf-8")) if (other["dir"] / "images.json").exists() else {}
            used |= {v["hash"] for v in j.values()}
        freed = 0
        for img in H.IMG_DIR.glob("*.png"):
            if img.stem not in used:
                img.unlink(); freed += 1
        (H.HIST_DIR / "changed.txt").write_text(f"deleted {r['dir'].name}", encoding="utf-8")
        print(f"deleted run {a.n} ({freed} unused figures removed). Run numbers of the other runs stay the same.")


if __name__ == "__main__":
    main()
