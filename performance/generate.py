"""Resolve historical pairs from the local CSV against a local serving catalog."""
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parent
LOCAL = "http://127.0.0.1:18137/api/v1/fighters?"
client = build_opener(ProxyHandler({}))


def resolve(name):
    with client.open(LOCAL + urlencode({"query": name}), timeout=5) as response:
        fighters = json.load(response)["items"]

    matches = [f for f in fighters if f["name"] == name and f["prediction_eligible"]]
    if len(matches) == 1:
        return matches[0]["id"]


def generate():
    pairs = []
    seen = set()

    with (ROOT.parent / "data/ufc_fight_results.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            names = [name.strip() for name in row["BOUT"].split(" vs. ")]
            if len(names) != 2 or any(name in seen for name in names):
                continue

            a, b = map(resolve, names)
            if not a or not b or a == b:
                continue

            pairs.append(dict(names=names, fighter_a_id=a, fighter_b_id=b))
            seen.update(names)
            if len(pairs) == 30:
                return pairs

    raise ValueError("Need 30 distinct matchups. Check the CSV and local database.")


if __name__ == "__main__":
    output = ROOT / "data/matchups.json"
    output.write_text(json.dumps(generate(), indent=2, ensure_ascii=False) + "\n")
