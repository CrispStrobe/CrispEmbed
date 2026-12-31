"""Integration examples for the continued Arabic GGUF and proofing-bin database."""
import argparse
import json
import subprocess
from pathlib import Path

from resources import BUNDLES

CASES = [
    ("عن عقيدة كل فرقة", "عَنْ عَقِيدَةِ كُلِّ فِرْقَةٍ"),
    ("في كل صناعة", "فِي كُلِّ صِنَاعَةٍ"),
    ("لم يحصل العلم", "لَمْ يَحْصُلْ"),
    ("الصلاة إلى غير القبلة", "إِلَى غَيْرِ القِبْلَةِ"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("helper", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    command = [args.helper, "--language", "ar", "--model", args.model,
               "--manifest", args.manifest, "--sha256", BUNDLES["proofing-bin"], "--classical"]
    failures = 0
    for text, expected in CASES:
        doc = json.loads(subprocess.check_output([*command, text]))
        actual = " ".join(
            t["analyses"][t["selected"]]["diac"] for t in doc["tokens"] if t.get("classical_rule")
        )
        print(text, actual)
        if actual != expected:
            failures += 1
            print("expected", expected)
    if failures:
        raise SystemExit(f"{failures} classical phrase mismatches")


if __name__ == "__main__":
    main()
