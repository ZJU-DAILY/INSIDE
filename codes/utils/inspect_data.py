import json

import os

from pprint import pprint

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_ROOT = os.path.join(os.path.dirname(CURRENT_DIR), "..", "..", "data")

PATH_STREAMINGQA = os.path.join(DATA_ROOT, "streamingqa", "train.jsonl")

PATH_NQ = os.path.join(DATA_ROOT, "NQ", "NQ-open.train.jsonl")

PATH_MS = os.path.join(DATA_ROOT, "MS", "train_v2.1.jsonl")


def inspect_jsonl(file_path):

    print(f"\n{'='*20} Inspecting JSONL: {os.path.basename(file_path)} {'='*20}")

    print(f"Path: {file_path}")

    if not os.path.exists(file_path):

        print(f"[Error] File not found. Please check if the file exists at this path.")

        return

    try:

        with open(file_path, "r", encoding="utf-8") as f:

            first_line = f.readline()

            if not first_line:

                print("File is empty.")

                return

            data = json.loads(first_line)

            print(f"[Data Type]: Dictionary (Line Object)")

            print(f"[Fields/Keys]: {list(data.keys())}")

            print("\n[Sample Data]:")

            pprint(data, depth=2)

    except Exception as e:

        print(f"Error reading JSONL: {e}")


def inspect_json(file_path):

    print(f"\n{'='*20} Inspecting JSON: {os.path.basename(file_path)} {'='*20}")

    print(f"Path: {file_path}")

    if not os.path.exists(file_path):

        print(f"[Error] File not found. Please check if the file exists at this path.")

        return

    try:

        print("Loading JSON file (this might take a moment)...")

        with open(file_path, "r", encoding="utf-8") as f:

            data = json.load(f)

        if isinstance(data, dict):

            print(f"[Top Level Keys]: {list(data.keys())}")

            if "query" in data and "passages" in data:

                print("[Structure]: MS MARCO style (query + passages)")

            elif "data" in data and isinstance(data["data"], list):

                print(
                    f"[Structure]: SQuAD style ('data' list with {len(data['data'])} items)"
                )

                first_item = data["data"][0]

                print(f"[Inner Item Keys]: {list(first_item.keys())}")

                print("\n[Sample Inner Item]:")

                pprint(first_item, depth=3)

            else:

                print("\n[Sample Data (Top Level)]:")

                subset = {k: data[k] for k in list(data.keys())[:3]}

                pprint(subset, depth=2)

        elif isinstance(data, list):

            print(f"[Structure]: List with {len(data)} items.")

            if len(data) > 0:

                print(f"[Item Keys]: {list(data[0].keys())}")

                print("\n[Sample Item]:")

                pprint(data[0], depth=2)

    except Exception as e:

        print(f"Error reading JSON: {e}")


if __name__ == "__main__":

    inspect_jsonl(PATH_STREAMINGQA)

    inspect_jsonl(PATH_NQ)

    inspect_jsonl(PATH_MS)
