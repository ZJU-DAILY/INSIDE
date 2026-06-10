import argparse

import ast

import csv

import json

import os

import random

from collections import defaultdict, deque

import torch

from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../data"))

DEFAULT_MODEL_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "../../models/Qwen2.5-7B-Instruct")
)

DATASET_CONFIG = {
    "popqa": {
        "train": os.path.join(DATA_ROOT, "popqa", "test.tsv"),
        "test": os.path.join(DATA_ROOT, "popqa", "test.tsv"),
        "type": "tsv_single",
    },
    "popqa_hotspot": {
        "path": os.path.join(DATA_ROOT, "popqa", "popqa_hotspot.jsonl"),
        "type": "jsonl_single",
        "split_idx": 70000,
    },
    "streamingqa": {
        "train": os.path.join(DATA_ROOT, "streamingqa", "train.jsonl"),
        "test": os.path.join(DATA_ROOT, "streamingqa", "eval.jsonl"),
        "type": "jsonl",
    },
    "MS": {
        "train": os.path.join(DATA_ROOT, "MS", "train_v2.1.jsonl"),
        "test": os.path.join(DATA_ROOT, "MS", "dev_v2.1.jsonl"),
        "type": "jsonl",
    },
    "eli5": {
        "train": os.path.join(DATA_ROOT, "eli5", "train.jsonl"),
        "test": os.path.join(DATA_ROOT, "eli5", "test.jsonl"),
        "type": "jsonl_eli5",
    },
    "gsm8k": {
        "train": os.path.join(DATA_ROOT, "gsm8k", "train.jsonl"),
        "test": os.path.join(DATA_ROOT, "gsm8k", "test.jsonl"),
        "type": "jsonl",
    },
    "spider": {
        "train": os.path.join(DATA_ROOT, "spider", "train_spider.json"),
        "test": os.path.join(DATA_ROOT, "spider", "dev.json"),
        "type": "spider",
    },
}


def normalize_answer_list(ans):

    if ans is None:

        return []

    if isinstance(ans, list):

        return [str(x).strip() for x in ans if str(x).strip()]

    text = str(ans).strip()

    return [text] if text else []


def load_dataset_split(name, split_type, limit=None, seed=42):

    if name not in DATASET_CONFIG:

        raise ValueError(f"Unsupported dataset: {name}")

    cfg = DATASET_CONFIG[name]

    data = []

    if cfg["type"] == "jsonl_single":

        path = cfg["path"]

    else:

        path = cfg["train"] if split_type == "train" else cfg["test"]

    if not os.path.exists(path):

        raise FileNotFoundError(f"Dataset file not found: {path}")

    if cfg["type"] == "tsv_single":

        with open(path, "r", encoding="utf-8") as f:

            reader = csv.reader(f, delimiter="\t")

            try:

                header = next(reader)

                q_idx = header.index("question")

                a_idx = header.index("possible_answers")

            except Exception:

                q_idx, a_idx = 15, 16

            rows = list(reader)

            random.seed(seed)

            random.shuffle(rows)

            boundary = 11267

            target_rows = rows[:boundary] if split_type == "train" else rows[boundary:]

            for row in target_rows:

                if len(row) <= max(q_idx, a_idx):

                    continue

                try:

                    ans_list = ast.literal_eval(row[a_idx])

                    if not isinstance(ans_list, list):

                        ans_list = [str(ans_list)]

                except Exception:

                    ans_list = [row[a_idx]]

                q = str(row[q_idx]).strip()

                if q:

                    data.append((q, normalize_answer_list(ans_list)))

    elif cfg["type"] == "jsonl_single":

        parsed_items = []

        with open(path, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line:

                    continue

                try:

                    obj = json.loads(line)

                except Exception:

                    continue

                q = str(obj.get("question", "")).strip()

                ans = normalize_answer_list(obj.get("answers"))

                if q and ans:

                    parsed_items.append((q, ans))

        random.seed(seed)

        random.shuffle(parsed_items)

        boundary = int(cfg.get("split_idx", 1000))

        data = (
            parsed_items[:boundary]
            if split_type == "train"
            else parsed_items[boundary:]
        )

    elif cfg["type"] == "jsonl":

        with open(path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        for line in lines:

            line = line.strip()

            if not line:

                continue

            try:

                obj = json.loads(line)

            except Exception:

                continue

            if "query" in obj:

                q = obj["query"]

            elif "question" in obj:

                q = obj["question"]

            else:

                continue

            if "answers" in obj:

                ans = obj["answers"]

            elif "answer" in obj:

                ans = obj["answer"]

            else:

                continue

            q = str(q).strip()

            ans = normalize_answer_list(ans)

            if not q or not ans:

                continue

            if name == "MS" and "No Answer Present." in ans:

                continue

            data.append((q, ans))

        random.seed(seed)

        random.shuffle(data)

    elif cfg["type"] == "jsonl_eli5":

        with open(path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        for line in lines:

            line = line.strip()

            if not line:

                continue

            try:

                obj = json.loads(line)

            except Exception:

                continue

            q = str(obj.get("title", "")).strip()

            ans_obj = obj.get("answers", {})

            ans = (
                normalize_answer_list(ans_obj.get("text", []))
                if isinstance(ans_obj, dict)
                else []
            )

            if q and ans:

                data.append((q, ans))

        random.seed(seed)

        random.shuffle(data)

    elif cfg["type"] == "spider":

        with open(path, "r", encoding="utf-8") as f:

            raw = f.read().strip()

        records = []

        if raw:

            try:

                parsed = json.loads(raw)

                records = parsed if isinstance(parsed, list) else [parsed]

            except Exception:

                for line in raw.splitlines():

                    line = line.strip()

                    if not line:

                        continue

                    try:

                        records.append(json.loads(line))

                    except Exception:

                        continue

        for obj in records:

            q = str(obj.get("question", "")).strip()

            sql = str(obj.get("query", "")).strip()

            if q and sql:

                data.append((q, [sql]))

        random.seed(seed)

        random.shuffle(data)

    if limit is not None:

        data = data[:limit]

    return data


def llm_judge(model, tokenizer, device, question, gt_list, prediction):

    if not prediction:

        return False

    clean_gts = [str(x).strip() for x in gt_list if str(x).strip()]

    if not clean_gts:

        return False

    pred_norm = prediction.lower().strip().rstrip(".")

    for gt in clean_gts:

        gt_norm = gt.lower().strip().rstrip(".")

        if pred_norm == gt_norm:

            return True

        if len(gt_norm) > 2 and len(pred_norm) > 2:

            if gt_norm in pred_norm or pred_norm in gt_norm:

                return True

    refs_str = " | ".join(clean_gts)

    prompt = (
        "You are an impartial judge. Compare the Candidate Answer with the Reference Answers.\n"
        f"Question: {question}\n"
        f"Reference Answers: [{refs_str}]\n"
        f"Candidate Answer: {prediction}\n\n"
        "Task: Determine if the Candidate Answer contains the same core information/entity as any of the Reference Answers.\n"
        "Output 'Yes' if they match conceptually, otherwise 'No'.\n"
        "Judgment:"
    )

    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )

    out = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()

    return "yes" in out.lower()


def read_prediction_dump(path, limit=None):

    if not os.path.exists(path):

        raise FileNotFoundError(f"Prediction file not found: {path}")

    records = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:

                continue

            try:

                rec = json.loads(line)

            except Exception:

                continue

            question = str(rec.get("question", "")).strip()

            prediction = str(rec.get("prediction", "")).strip()

            day = int(rec.get("day", 0) or 0)

            if question:

                records.append(
                    {"day": day, "question": question, "prediction": prediction}
                )

            if limit is not None and len(records) >= limit:

                break

    return records


def build_label_matcher(dataset_items):

    question_to_answers = defaultdict(list)

    for q, ans in dataset_items:

        question_to_answers[q].append(ans)

    queue_matcher = {q: deque(v) for q, v in question_to_answers.items()}

    first_matcher = {q: v[0] for q, v in question_to_answers.items() if v}

    return queue_matcher, first_matcher


def choose_match_mode(pred_records, dataset_items, user_mode):

    if user_mode in ("ordered", "question"):

        return user_mode

    if not pred_records or not dataset_items:

        return "question"

    n = min(len(pred_records), len(dataset_items))

    if n == 0:

        return "question"

    ordered_hit = 0

    for i in range(n):

        if pred_records[i]["question"] == dataset_items[i][0]:

            ordered_hit += 1

    ratio = ordered_hit / n

    if len(pred_records) == len(dataset_items) and ratio >= 0.9:

        return "ordered"

    return "question"


def evaluate_prediction_dump(args):

    pred_path = os.path.abspath(args.prediction_file)

    model_path = os.path.abspath(args.model_path or DEFAULT_MODEL_PATH)

    output_json = os.path.abspath(args.output_json)

    detail_jsonl = os.path.abspath(args.detail_jsonl)

    print(f"[Info] Dataset: {args.dataset}")

    print(f"[Info] Prediction file: {pred_path}")

    print(f"[Info] Model path: {model_path}")

    pred_records = read_prediction_dump(pred_path, limit=args.limit)

    if not pred_records:

        raise RuntimeError("No valid prediction records found in input JSONL.")

    dataset_items = load_dataset_split(
        name=args.dataset,
        split_type=args.split,
        limit=args.dataset_limit,
        seed=args.seed,
    )

    if not dataset_items:

        raise RuntimeError("No valid dataset labels loaded.")

    mode = choose_match_mode(pred_records, dataset_items, args.match_mode)

    print(f"[Info] Match mode: {mode}")

    print(f"[Info] Predictions: {len(pred_records)}, Labels: {len(dataset_items)}")

    queue_matcher, first_matcher = build_label_matcher(dataset_items)

    indexed_items = list(dataset_items)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[Info] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)

    model.eval()

    total = 0

    correct = 0

    missing_label = 0

    day_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    details = []

    judge_cache = {}

    for i, rec in enumerate(tqdm(pred_records, desc="Re-evaluating")):

        q = rec["question"]

        pred = rec["prediction"]

        day = int(rec["day"])

        gt_list = []

        if mode == "ordered" and i < len(indexed_items):

            ordered_q, ordered_ans = indexed_items[i]

            if ordered_q == q:

                gt_list = ordered_ans

            else:

                if queue_matcher.get(q):

                    gt_list = queue_matcher[q].popleft()

                elif q in first_matcher:

                    gt_list = first_matcher[q]

        else:

            if queue_matcher.get(q):

                gt_list = queue_matcher[q].popleft()

            elif q in first_matcher:

                gt_list = first_matcher[q]

        if not gt_list:

            missing_label += 1

            details.append(
                {
                    "day": day,
                    "question": q,
                    "prediction": pred,
                    "gt_list": [],
                    "is_correct": None,
                    "error": "label_not_found",
                }
            )

            continue

        total += 1

        day_stats[day]["total"] += 1

        cache_key = (q, "||".join(gt_list), pred)

        if cache_key in judge_cache:

            is_correct = judge_cache[cache_key]

        else:

            is_correct = bool(llm_judge(model, tokenizer, device, q, gt_list, pred))

            judge_cache[cache_key] = is_correct

        if is_correct:

            correct += 1

            day_stats[day]["correct"] += 1

        details.append(
            {
                "day": day,
                "question": q,
                "prediction": pred,
                "gt_list": gt_list,
                "is_correct": is_correct,
            }
        )

    accuracy = (correct / total) if total > 0 else 0.0

    day_summary = []

    for d in sorted(day_stats.keys()):

        dt = day_stats[d]["total"]

        dc = day_stats[d]["correct"]

        day_summary.append(
            {
                "day": d,
                "total": dt,
                "correct": dc,
                "accuracy": (dc / dt) if dt > 0 else 0.0,
            }
        )

    result = {
        "dataset": args.dataset,
        "split": args.split,
        "prediction_file": pred_path,
        "model_path": model_path,
        "seed": args.seed,
        "match_mode": mode,
        "total_predictions": len(pred_records),
        "evaluated": total,
        "correct": correct,
        "accuracy": accuracy,
        "missing_label": missing_label,
        "day_summary": day_summary,
        "detail_jsonl": detail_jsonl,
    }

    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    os.makedirs(os.path.dirname(detail_jsonl), exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:

        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(detail_jsonl, "w", encoding="utf-8") as f:

        for item in details:

            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("\n=== Re-evaluation Summary ===")

    print(f"Evaluated      : {total}")

    print(f"Correct        : {correct}")

    print(f"Accuracy       : {accuracy:.4%}")

    print(f"Missing labels : {missing_label}")

    print(f"Summary JSON   : {output_json}")

    print(f"Detail JSONL   : {detail_jsonl}")


def parse_args():

    parser = argparse.ArgumentParser(
        description="Re-evaluate saved prediction dump using dataset labels and LLM judge.",
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASET_CONFIG.keys()),
        help="Dataset name.",
    )

    parser.add_argument(
        "--prediction-file", required=True, help="Path to prediction dump JSONL."
    )

    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "test"],
        help="Which split to load labels from. Default: test.",
    )

    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Judge model path. Default: ../../models/Qwen2.5-7B-Instruct",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Shuffle seed used for dataset split reconstruction. Keep same as experiment.",
    )

    parser.add_argument(
        "--match-mode",
        default="auto",
        choices=["auto", "ordered", "question"],
        help="Label matching mode for prediction rows.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate first N prediction records.",
    )

    parser.add_argument(
        "--dataset-limit",
        type=int,
        default=None,
        help="Optional cap for loaded dataset labels.",
    )

    parser.add_argument(
        "--output-json",
        default=os.path.abspath(
            os.path.join(CURRENT_DIR, "../../log/rejudge_summary.json")
        ),
        help="Path to save summary JSON.",
    )

    parser.add_argument(
        "--detail-jsonl",
        default=os.path.abspath(
            os.path.join(CURRENT_DIR, "../../log/rejudge_details.jsonl")
        ),
        help="Path to save per-sample result JSONL.",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    evaluate_prediction_dump(args)


if __name__ == "__main__":

    main()
