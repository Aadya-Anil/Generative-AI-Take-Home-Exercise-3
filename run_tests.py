"""Run the ShallowMail search tests: python tests/run_tests.py

Calls: python shallowmail.py search QUERY --top-k N --json
Expects on stdout a ranked JSON list such as [{"id": "0001", "score": 0.9}],
or [] when nothing is found.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "cases.jsonl"
SCRIPT = ROOT / "shallowmail.py"
REQUIRED = {"exact": 3, "field": 3, "paraphrase": 2, "no_match": 2, "robustness": 3}
TIMEOUT_SECONDS = 60


def search(query, top_k):
    """Return ranked message IDs. Raise if the call or its output is invalid."""
    command = [sys.executable, str(SCRIPT), "search", query,
               "--top-k", str(top_k), "--json"]
    done = subprocess.run(command, cwd=ROOT, capture_output=True,
                          encoding="utf-8", timeout=TIMEOUT_SECONDS)
    if done.returncode != 0:
        raise RuntimeError(f"exit code {done.returncode}: {done.stderr.strip()[-500:]}")
    results = json.loads(done.stdout)
    if not isinstance(results, list):
        raise ValueError("output is not a JSON list")
    ids = [result["id"] for result in results]
    if not all(isinstance(i, str) for i in ids):
        raise ValueError("every id must be a string")
    if len(ids) > top_k:
        raise ValueError(f"returned {len(ids)} results, top_k is {top_k}")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in results")
    return ids


def main():
    lines = CASES.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    passed = dict.fromkeys(REQUIRED, 0)
    total = dict.fromkeys(REQUIRED, 0)
    errors = 0

    for case in cases:
        category, expected = case["category"], case["expected_ids"]
        total[category] += 1
        try:
            ids = search(case["query"], case["top_k"])
        except Exception as exc:  # report it and carry on with the other cases
            errors += 1
            print(f"ERROR {case['case_id']}: {exc}")
            continue
        ok = set(expected) <= set(ids) if expected else not ids
        passed[category] += ok
        print(f"{'PASS ' if ok else 'FAIL '} {case['case_id']}: {case['query']!r}")
        if not ok:
            print(f"      expected {expected or 'no results'}, got {ids}")

    print()
    success = errors == 0
    for category, needed in REQUIRED.items():
        met = passed[category] >= needed
        success = success and met
        print(f"{category:<11} {passed[category]}/{total[category]} "
              f"(need {needed}) {'ok' if met else 'BELOW TARGET'}")
    print(f"errors      {errors}")
    print("\nSUITE PASSED" if success else "\nSUITE FAILED")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
