import os

import sys

import json

import math

import torch

import shutil

from tqdm import tqdm

from collections import defaultdict

from transformers import AutoTokenizer, AutoModelForCausalLM

DATA_ROOT = os.path.join(os.path.dirname(__file__), "../../data")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/Qwen2.5-7B-Instruct")

TARGET_FILE = os.path.join(DATA_ROOT, "popqa", "popqa_hotspot_train.jsonl")

BACKUP_FILE = os.path.join(DATA_ROOT, "popqa", "popqa_hotspot_train.jsonl.bak")

SCALE_FACTOR = 2

MIN_S_POP_THRESHOLD = 300

MAX_VARIANTS = 20

BATCH_SIZE = 16


def calculate_variants_count(s_pop):

    if s_pop < MIN_S_POP_THRESHOLD:

        return 0

    count = int(math.log10(s_pop) * SCALE_FACTOR)

    return min(count, MAX_VARIANTS)


def build_prompt(question, num):

    return (
        f"You are a data augmentation assistant. Rewrite the user's question into {num} different versions.\n"
        "Requirements:\n"
        "1. The meaning must remain EXACTLY the same.\n"
        "2. The answer to the question must remain EXACTLY the same.\n"
        "3. Output ONLY a JSON list of strings.\n\n"
        'Example User: "Who produced the film scripps national spelling bee?"\n'
        'Example Output: ["Who is the producer of scripps national spelling bee?", "Can you tell me who produced the movie scripps national spelling bee?", "Production credit for the film scripps national spelling bee goes to whom?"]\n\n'
        f'User: "{question}"\n'
        "Output:"
    )


def main():

    print("=== popqa Hotspot Repair Tool ===")

    if not os.path.exists(TARGET_FILE):

        print(f"Error: Target file not found: {TARGET_FILE}")

        return

    print(f"Scanning {TARGET_FILE}...")

    all_records = []

    source_to_variants_count = defaultdict(int)

    with open(TARGET_FILE, "r", encoding="utf-8") as f:

        for line in f:

            try:

                obj = json.loads(line)

                all_records.append(obj)

                if obj.get("is_variant", False):

                    src_id = obj.get("variant_source_id")

                    if src_id:

                        source_to_variants_count[src_id] += 1

            except:

                continue

    print(f"Total records loaded: {len(all_records)}")

    repair_tasks = []

    for idx, rec in enumerate(all_records):

        if rec.get("is_hotspot_source", False):

            s_pop = rec.get("s_pop", 0)

            src_id = rec.get("id")

            existing_count = source_to_variants_count.get(src_id, 0)

            target_count = calculate_variants_count(s_pop)

            if existing_count == 0 and target_count > 0:

                repair_tasks.append((idx, rec, target_count))

    if not repair_tasks:

        print("No orphaned hotspot sources found. Dataset looks healthy.")

        return

    print(f"Found {len(repair_tasks)} hotspot sources with MISSING variants.")

    print("Starting repair process...")

    print(f"Loading Qwen from {MODEL_PATH}...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:

        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

        tokenizer.padding_side = "left"

        if tokenizer.pad_token is None:

            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True
        ).to(device)

        model.eval()

    except Exception as e:

        print(f"Error loading model: {e}")

        return

    new_variants_map = defaultdict(list)

    for i in tqdm(range(0, len(repair_tasks), BATCH_SIZE), desc="Repairing"):

        batch = repair_tasks[i : i + BATCH_SIZE]

        prompts = [build_prompt(t[1]["question"], t[2]) for t in batch]

        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(device)

        with torch.no_grad():

            outputs = model.generate(
                **inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9
            )

        generated_texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for j, full_text in enumerate(generated_texts):

            original_idx, task_item, num_needed = batch[j]

            response = full_text

            variants = []

            try:

                start = response.rfind("[")

                end = response.rfind("]")

                if start != -1 and end != -1:

                    variants = json.loads(response[start : end + 1])

            except:

                pass

            if not variants:

                lines = response.split("\n")

                for line in lines:

                    line = line.strip()

                    if line.startswith('"') and line.endswith('"') and len(line) > 5:

                        variants.append(line.strip('"'))

            valid_variants = [v for v in variants if isinstance(v, str) and len(v) > 5][
                :num_needed
            ]

            created_objs = []

            for v_idx, var_text in enumerate(valid_variants):

                var_record = {
                    "id": f"{task_item['id']}_var_{v_idx}",
                    "question": var_text,
                    "answers": task_item["answers"],
                    "s_pop": task_item["s_pop"],
                    "is_original": False,
                    "is_variant": True,
                    "variant_source_id": task_item["id"],
                    "is_hotspot_source": False,
                }

                created_objs.append(var_record)

            if created_objs:

                new_variants_map[original_idx] = created_objs

    print(f"Backing up original file to {BACKUP_FILE}...")

    shutil.copy(TARGET_FILE, BACKUP_FILE)

    print("Rewriting file with repaired data...")

    with open(TARGET_FILE, "w", encoding="utf-8") as f_out:

        total_written = 0

        repaired_count = 0

        for idx, rec in enumerate(all_records):

            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

            total_written += 1

            if idx in new_variants_map:

                variants = new_variants_map[idx]

                for v in variants:

                    f_out.write(json.dumps(v, ensure_ascii=False) + "\n")

                    total_written += 1

                repaired_count += 1

    print(f"Repair Complete.")

    print(f"  - Repaired Sources: {repaired_count}")

    print(f"  - Total Lines Written: {total_written}")

    del model

    del tokenizer

    torch.cuda.empty_cache()


if __name__ == "__main__":

    main()
