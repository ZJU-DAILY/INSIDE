import os

import csv

import json

import math

import ast

import torch

import random

from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM

DATA_ROOT = os.path.join(os.path.dirname(__file__), "../../data")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../models/Qwen2.5-7B-Instruct")

INPUT_FILE = os.path.join(DATA_ROOT, "popqa", "test.tsv")

OUTPUT_TRAIN_FILE = os.path.join(DATA_ROOT, "popqa", "popqa_hotspot_train.jsonl")

OUTPUT_TEST_FILE = os.path.join(DATA_ROOT, "popqa", "popqa_hotspot_test.jsonl")

TRAIN_RATIO = 0.8

SPLIT_SEED = 42

SCALE_FACTOR = 2

MIN_S_POP_THRESHOLD = 300

MAX_VARIANTS = 20

BATCH_SIZE = 16


def load_popqa_raw(path):

    print(f"Loading raw data from {path}...")

    data = []

    with open(path, "r", encoding="utf-8") as f:

        reader = csv.reader(f, delimiter="\t")

        try:

            header = next(reader)

            try:

                id_idx = header.index("id")

                q_idx = header.index("question")

                a_idx = header.index("possible_answers")

                pop_idx = header.index("s_pop")

            except:

                id_idx = 0

                q_idx = 15

                a_idx = 16

                pop_idx = 14

                for i, h in enumerate(header):

                    if "s_pop" in h:

                        pop_idx = i

                        break

        except Exception as e:

            print(f"Header parsing error: {e}")

            return []

        rows = list(reader)

        print(f"Found {len(rows)} rows.")

        for row in rows:

            if len(row) > max(q_idx, a_idx, pop_idx):

                try:

                    raw_id = row[id_idx]

                    q = row[q_idx]

                    ans_str = row[a_idx]

                    pop_str = row[pop_idx]

                    try:

                        ans_list = ast.literal_eval(ans_str)

                        if not isinstance(ans_list, list):

                            ans_list = [str(ans_list)]

                    except:

                        ans_list = [ans_str]

                    try:

                        s_pop = int(float(pop_str))

                    except:

                        s_pop = 0

                    data.append(
                        {
                            "id": raw_id,
                            "question": q,
                            "answers": ans_list,
                            "s_pop": s_pop,
                        }
                    )

                except:

                    continue

    return data


def split_raw_data(raw_data, train_ratio=0.8, seed=42):

    if not raw_data:

        return [], []

    shuffled = list(raw_data)

    rng = random.Random(seed)

    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_ratio)

    split_idx = max(1, min(split_idx, len(shuffled) - 1))

    train_data = shuffled[:split_idx]

    test_data = shuffled[split_idx:]

    return train_data, test_data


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


def parse_variants_from_response(response):

    variants = []

    try:

        start = response.rfind("[")

        end = response.rfind("]")

        if start != -1 and end != -1 and start < end:

            obj = json.loads(response[start : end + 1])

            if isinstance(obj, list):

                variants = obj

    except Exception:

        pass

    if not variants:

        for line in response.split("\n"):

            line = line.strip()

            if line.startswith('"') and line.endswith('"') and len(line) > 5:

                variants.append(line.strip('"'))

    return variants


def read_processed_source_ids(output_file):

    processed_ids = set()

    if not os.path.exists(output_file):

        return processed_ids

    with open(output_file, "r", encoding="utf-8") as f:

        for line in f:

            try:

                obj = json.loads(line)

                if obj.get("is_original", False):

                    processed_ids.add(obj["id"])

            except Exception:

                continue

    return processed_ids


def process_split(
    split_name, split_data, output_file, tokenizer=None, model=None, device=None
):

    print(f"\n=== Processing split: {split_name} ===")

    print(f"Target output: {output_file}")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    processed_ids = read_processed_source_ids(output_file)

    if processed_ids:

        print(
            f"Found {len(processed_ids)} processed source items in {split_name}. Resuming..."
        )

    tasks_to_augment = []

    items_to_keep = []

    for item in split_data:

        if item["id"] in processed_ids:

            continue

        num = calculate_variants_count(item["s_pop"])

        if num > 0:

            tasks_to_augment.append((item, num))

        else:

            items_to_keep.append(item)

    print(f"Pending in {split_name}: {len(tasks_to_augment) + len(items_to_keep)}")

    print(f"  - To Augment: {len(tasks_to_augment)}")

    print(f"  - To Keep As-Is: {len(items_to_keep)}")

    if tasks_to_augment and (tokenizer is None or model is None or device is None):

        raise RuntimeError(
            f"Split {split_name} has hotspot items to augment, but model/tokenizer is not initialized."
        )

    with open(output_file, "a", encoding="utf-8") as f_out:

        if tasks_to_augment:

            for i in tqdm(
                range(0, len(tasks_to_augment), BATCH_SIZE),
                desc=f"Augmenting {split_name}",
            ):

                batch_tasks = tasks_to_augment[i : i + BATCH_SIZE]

                prompts = [build_prompt(t[0]["question"], t[1]) for t in batch_tasks]

                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(device)

                with torch.no_grad():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                    )

                generated_texts = tokenizer.batch_decode(
                    outputs, skip_special_tokens=True
                )

                for j, full_text in enumerate(generated_texts):

                    task_item, num_needed = batch_tasks[j]

                    variants = parse_variants_from_response(full_text)

                    orig_record = task_item.copy()

                    orig_record["is_original"] = True

                    orig_record["is_variant"] = False

                    orig_record["variant_source_id"] = None

                    orig_record["is_hotspot_source"] = True

                    orig_record["data_split"] = split_name

                    f_out.write(json.dumps(orig_record, ensure_ascii=False) + "\n")

                    valid_variants = [
                        v for v in variants if isinstance(v, str) and len(v.strip()) > 5
                    ][:num_needed]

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
                            "data_split": split_name,
                        }

                        f_out.write(json.dumps(var_record, ensure_ascii=False) + "\n")

                f_out.flush()

        if items_to_keep:

            for idx, item in enumerate(
                tqdm(items_to_keep, desc=f"Writing {split_name} non-hotspots"), start=1
            ):

                record = item.copy()

                record["is_original"] = True

                record["is_variant"] = False

                record["variant_source_id"] = None

                record["is_hotspot_source"] = False

                record["data_split"] = split_name

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if idx % 100 == 0:

                    f_out.flush()


def load_model_and_tokenizer(model_path):

    print(f"Loading Qwen from {model_path}...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)

    model.eval()

    return tokenizer, model, device


def main():

    print("=== popqa Hotspot Augmentation Generator ===")

    raw_data = load_popqa_raw(INPUT_FILE)

    if not raw_data:

        print("No data loaded.")

        return

    train_raw, test_raw = split_raw_data(raw_data, TRAIN_RATIO, SPLIT_SEED)

    print("\nRaw split finished:")

    print(f"  - Train raw size: {len(train_raw)}")

    print(f"  - Test raw size: {len(test_raw)}")

    need_augmentation = any(calculate_variants_count(x["s_pop"]) > 0 for x in raw_data)

    tokenizer = None

    model = None

    device = None

    if need_augmentation:

        try:

            tokenizer, model, device = load_model_and_tokenizer(MODEL_PATH)

        except Exception as e:

            print(f"Error loading model: {e}")

            return

    process_split(
        split_name="train",
        split_data=train_raw,
        output_file=OUTPUT_TRAIN_FILE,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )

    process_split(
        split_name="test",
        split_data=test_raw,
        output_file=OUTPUT_TEST_FILE,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )

    if model is not None:

        del model

    if tokenizer is not None:

        del tokenizer

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    print("\nDone.")

    print(f"Train hotspot saved to: {OUTPUT_TRAIN_FILE}")

    print(f"Test hotspot saved to: {OUTPUT_TEST_FILE}")


if __name__ == "__main__":

    main()
