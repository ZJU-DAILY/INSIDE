import os

import argparse

from transformers import AutoTokenizer

from tqdm import tqdm


def main():

    LOG_FILE = "../../log/debug_MS_20260301_114938.log"

    MODEL_PATH = "../../models/Qwen2.5-7B-Instruct"

    if not os.path.exists(LOG_FILE):

        print(f"[Error] Log file not found: {LOG_FILE}")

        return

    print(f"Loading Tokenizer from {MODEL_PATH}...")

    try:

        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    except Exception as e:

        print(f"[Error] Failed to load tokenizer: {e}")

        return

    total_tokens = 0

    query_count = 0

    in_pred = False

    current_pred_lines = []

    print(f"Parsing log file: {LOG_FILE}...")

    with open(LOG_FILE, "r", encoding="utf-8") as f:

        lines = f.readlines()

    for line in tqdm(lines, desc="Counting Tokens"):

        if "[Result] Pred:" in line:

            in_pred = True

            pred_part = line.split("[Result] Pred:")[1].strip()

            if pred_part:

                current_pred_lines.append(pred_part)

            continue

        if in_pred and "Judge:" in line:

            in_pred = False

            full_pred_text = "\n".join(current_pred_lines).strip()

            tokens = tokenizer.encode(full_pred_text, add_special_tokens=False)

            total_tokens += len(tokens)

            query_count += 1

            current_pred_lines = []

            continue

        if in_pred:

            current_pred_lines.append(line.strip())

    print("\n" + "=" * 40)

    print("📊 Token Count Summary")

    print("=" * 40)

    print(f"Log File Processed   : {os.path.basename(LOG_FILE)}")

    print(f"Total Queries Found  : {query_count}")

    print(f"Total Output Tokens  : {total_tokens}")

    if query_count > 0:

        print(f"Avg Tokens / Query   : {total_tokens / query_count:.2f}")

    print("=" * 40)


if __name__ == "__main__":

    main()
