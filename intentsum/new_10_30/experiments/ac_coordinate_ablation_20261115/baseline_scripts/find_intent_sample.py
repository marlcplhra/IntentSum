#!/usr/bin/env python3
"""Find sample ID(s) in android_in_the_zoo by intent/instruction text."""

import json
import sys
from pathlib import Path

DATASET_ROOT = Path(__file__).resolve().parents[2] / "android_in_the_zoo"


def build_index(root: Path) -> dict[str, list[str]]:
    """Build a mapping from instruction text to list of episode_ids."""
    index: dict[str, list[str]] = {}
    for json_path in root.rglob("*.json"):
        with open(json_path) as f:
            data = json.load(f)
        instruction = data[0]["instruction"]
        episode_id = data[0]["episode_id"]
        index.setdefault(instruction, []).append(episode_id)
    return index


def main():
    if len(sys.argv) < 2:
        print("Usage: python find_intent_sample.py <intent_text>")
        print("       python find_intent_sample.py --exact <intent_text>")
        print("       python find_intent_sample.py --list  # list all unique intents")
        sys.exit(1)

    arg = sys.argv[1]

    if arg == "--list":
        index = build_index(DATASET_ROOT)
        for instruction in sorted(index):
            print(instruction)
        return

    exact = arg == "--exact"
    query = sys.argv[2] if exact else arg

    if not DATASET_ROOT.exists():
        print(f"Dataset root not found: {DATASET_ROOT}")
        sys.exit(1)

    index = build_index(DATASET_ROOT)

    if exact:
        episode_ids = index.get(query, [])
        if episode_ids:
            for eid in episode_ids:
                print(eid)
        else:
            print(f"No sample found with exact intent: {query}")
            sys.exit(1)
    else:
        # Substring match
        found = False
        for instruction, episode_ids in index.items():
            if query in instruction:
                found = True
                for eid in episode_ids:
                    print(f"{eid}\t{instruction}")
        if not found:
            print(f"No sample found containing: {query}")
            sys.exit(1)


if __name__ == "__main__":
    main()
