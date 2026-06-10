import os

import sys

import time

import json

import csv

import ast

import re

import random

import subprocess

import threading

import gc

from collections import Counter

import numpy as np

import torch

from tqdm import tqdm

from datetime import datetime

from concurrent.futures import ThreadPoolExecutor

current_dir = os.path.dirname(os.path.abspath(__file__))

core_dir = os.path.abspath(os.path.join(current_dir, "../core"))

sys.path.append(core_dir)

from index import ExemplarCache, OnlineClusterIndex, EvictionPolicy

from router import QueryRouter

from assembler import QueryAssembler

from learner import FastLearner

from sql_prompt_generator import SQLPromptGenerator

from transformers import AutoTokenizer, AutoModelForCausalLM

CURRENT_DATASET = "MS"

METHODS = ["Our-System"]

EVICTION_POLICIES = [EvictionPolicy.PROPOSED]

EXPERIMENT_MODE = "e2e"

TEST_DAYS = 1

SAMPLES_PER_DAY = 100

INIT_INDEX_SIZE = 1000000

GOOAQ_INIT_INDEX_SIZE = 3200000

EVICTION_BUFFER = 410336

DAILY_SLOW_LEARN_MAX_SAMPLES = 0

similarity_threshold = 0.97

ENABLE_SHARED_WARMUP_POLICY_EVAL = False

SHARED_WARMUP_DAYS = 5

POLICY_EVAL_DAYS = 1

REUSE_SHARED_WARMUP_SNAPSHOT_IF_EXISTS = True

ENABLE_MIN_DIAGNOSTICS = True

DIAG_LOW_I_THRESHOLD = 0.30

THROUGHPUT_CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]

THROUGHPUT_DURATION_SEC = 60

THROUGHPUT_WARMUP_SEC = 5

THROUGHPUT_SAMPLE_SIZE = 1000

THROUGHPUT_SIMULATE_CLOUD_LATENCY = True

ROUTING_MODE = "internalization"

TARGET_OFFLOAD_RATE = 0.50

PPL_OFFLOAD_THRESHOLD = 1.5

RETRIEVAL_PROFILE = "default"

ROUTER_USE_SEMANTIC_PATH = True

ROUTER_USE_KEYWORD_PATH = True

BM25_CANDIDATE_POOL_SIZE = 64

HYBRID_DENSE_WEIGHT = 0.7

COST_INPUT_PER_1M = 2.0

COST_OUTPUT_PER_1M = 3.0

DATA_ROOT = os.path.join(current_dir, "../../data")

MODEL_PATH = os.path.join(current_dir, "../../models/Qwen2.5-7B-Instruct")

CACHE_DIR = os.path.join(DATA_ROOT, "cloud_cache")

RESULT_FILE = os.path.join(
    current_dir,
    f"../../log/{CURRENT_DATASET}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
)

SQL_EVAL_DIR = os.path.join(current_dir, "test-suite-sql-eval-master")

SQL_EVAL_DATABASE_DIR = os.path.join(SQL_EVAL_DIR, "database")

SPIDER_EVAL_ENABLED = True

SPIDER_EVAL_TYPE = "all"

SPIDER_EVAL_PLUG_VALUE = True

SPIDER_EVAL_KEEP_DISTINCT = False

SPIDER_EVAL_PROGRESS_BAR = False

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
    "gooaq": {
        "path": os.path.join(DATA_ROOT, "gooaq", "gooaq.jsonl"),
        "split": os.path.join(DATA_ROOT, "gooaq", "split.json"),
        "type": "jsonl_gooaq",
    },
    "spider": {
        "train": os.path.join(DATA_ROOT, "spider", "train_spider.json"),
        "test": os.path.join(DATA_ROOT, "spider", "dev.json"),
        "tables": os.path.join(DATA_ROOT, "spider", "tables.json"),
        "type": "spider",
    },
}

LOG_DIR = os.path.abspath(os.path.join(current_dir, "..", "..", "log"))

os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

log_filename = f"{CURRENT_DATASET}_{timestamp}.log"

log_path = os.path.join(LOG_DIR, log_filename)

f_log = open(log_path, "w", encoding="utf-8")


def log_progress(msg):

    print(msg)

    f_log.write(msg + "\n")

    f_log.flush()


BRANCH_DETAIL_KEYS = [
    "retrieval",
    "assemble_icl",
    "assemble_zero_shot",
    "local_infer_tokenize",
    "local_infer_generate",
    "local_infer_decode_postprocess",
    "local_infer_score",
    "local_infer_total",
    "cloud_generate",
    "loss_compute",
]


def init_branch_detail_values():

    return {k: [] for k in BRANCH_DETAIL_KEYS}


def extract_branch_detail(latency_breakdown):

    detail_raw = {}

    if isinstance(latency_breakdown, dict):

        detail_raw = latency_breakdown.get("branch_execution_detail", {}) or {}

    detail = {}

    for key in BRANCH_DETAIL_KEYS:

        try:

            detail[key] = float(detail_raw.get(key, 0.0) or 0.0)

        except Exception:

            detail[key] = 0.0

    return detail


def get_eviction_timing_snapshot(index_obj):

    if index_obj is None:

        return {"time_s": 0.0, "calls": 0, "items": 0}

    try:

        if hasattr(index_obj, "get_eviction_timing_stats"):

            stats = index_obj.get_eviction_timing_stats() or {}

            return {
                "time_s": float(stats.get("total_time_s", 0.0) or 0.0),
                "calls": int(stats.get("total_calls", 0) or 0),
                "items": int(stats.get("total_items", 0) or 0),
            }

    except Exception:

        pass

    return {
        "time_s": float(getattr(index_obj, "eviction_total_time_s", 0.0) or 0.0),
        "calls": int(getattr(index_obj, "eviction_total_calls", 0) or 0),
        "items": int(getattr(index_obj, "eviction_total_items", 0) or 0),
    }


def diff_eviction_timing(end_snapshot, start_snapshot):

    total_time_s = max(
        float(end_snapshot.get("time_s", 0.0))
        - float(start_snapshot.get("time_s", 0.0)),
        0.0,
    )

    total_calls = max(
        int(end_snapshot.get("calls", 0)) - int(start_snapshot.get("calls", 0)), 0
    )

    total_items = max(
        int(end_snapshot.get("items", 0)) - int(start_snapshot.get("items", 0)), 0
    )

    return {
        "total_time_s": total_time_s,
        "total_calls": total_calls,
        "total_items": total_items,
        "avg_time_per_item_s": (total_time_s / max(total_items, 1)),
        "avg_time_per_call_s": (total_time_s / max(total_calls, 1)),
    }


class MockCloudClient:

    def __init__(self, dataset_name, provider="deepseek"):

        self.dataset_name = dataset_name

        self.cache_map = {}

        filename = f"{dataset_name}_{provider}_benchmark.jsonl"

        path = os.path.join(CACHE_DIR, filename)

        log_progress(f"[MockClient] Loading cache from {path}...")

        if os.path.exists(path):

            with open(path, "r", encoding="utf-8") as f:

                for line in f:

                    try:

                        rec = json.loads(line)

                        q = str(rec.get("question", ""))

                        db_id = str(rec.get("db_id", "")).strip()

                        key = rec.get("cache_key") or (
                            f"{q}||{db_id}" if self.dataset_name == "spider" else q
                        )

                        if key:

                            self.cache_map[key] = rec

                    except:

                        pass

            log_progress(f"[MockClient] Loaded {len(self.cache_map)} records.")

        else:

            log_progress(
                f"[MockClient] Warning: Cache file not found! Cloud calls will fail."
            )

    def _build_key(self, query: str, query_meta: dict = None) -> str:

        if self.dataset_name == "spider":

            db_id = ""

            if isinstance(query_meta, dict):

                db_id = str(query_meta.get("db_id", "")).strip()

            return f"{query}||{db_id}"

        return query

    def generate(
        self, query: str, system_prompt: str = None, query_meta: dict = None
    ) -> str:

        key = self._build_key(query, query_meta)

        if key in self.cache_map:

            return self.cache_map[key]["cloud_pred"]

        else:

            log_progress(f"Cache Miss for query: {query}...")

        return "Error: Cache Miss"

    def get_metrics(self, query: str, query_meta: dict = None):

        key = self._build_key(query, query_meta)

        if key in self.cache_map:

            rec = self.cache_map[key]

            return {
                "latency": rec.get("latency", 0.5),
                "input_tokens": rec.get("input_tokens", 0),
                "output_tokens": rec.get("output_tokens", 0),
                "judge_correct": rec.get("judge_correct", None),
            }

        return {"latency": 0, "input_tokens": 0, "output_tokens": 0}


def load_dataset_split(name, split_type, limit=None, seed=42):

    cfg = DATASET_CONFIG[name]

    data = []

    if cfg["type"] in ["jsonl_single", "jsonl_gooaq"]:

        path = cfg["path"]

    else:

        path = cfg["train"] if split_type == "train" else cfg["test"]

    if not os.path.exists(path):

        print(f"Error: {path} not found")

        return []

    if not os.path.exists(path):

        log_progress(f"Error: {path} not found")

        return []

    if cfg["type"] == "tsv_single":

        with open(path, "r", encoding="utf-8") as f:

            reader = csv.reader(f, delimiter="\t")

            try:

                header = next(reader)

                q_idx = header.index("question")

                a_idx = header.index("possible_answers")

            except:

                q_idx, a_idx = 15, 16

            rows = list(reader)

            random.seed(seed)

            random.shuffle(rows)

            boundary = 11267

            target_rows = rows[:boundary] if split_type == "train" else rows[boundary:]

            for row in target_rows:

                if len(row) > max(q_idx, a_idx):

                    try:

                        ans_list = ast.literal_eval(row[a_idx])

                        if not isinstance(ans_list, list):

                            ans_list = [str(ans_list)]

                    except:

                        ans_list = [row[a_idx]]

                    data.append((row[q_idx], ans_list))

    elif cfg["type"] == "jsonl_single":

        with open(path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        parsed_items = []

        for line in lines:

            try:

                obj = json.loads(line)

                q = obj.get("question")

                ans = obj.get("answers")

                if q and ans:

                    parsed_items.append((q, ans))

            except:

                continue

        random.seed(seed)

        random.shuffle(parsed_items)

        boundary = cfg.get("split_idx", 1000)

        if split_type == "train":

            data = parsed_items[:boundary]

        else:

            data = parsed_items[boundary:]

    elif cfg["type"] == "jsonl":

        with open(path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        for line in lines:

            try:

                obj = json.loads(line)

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

                if not isinstance(ans, list):

                    ans = [str(ans)]

                if name == "MS" and (not ans or "No Answer Present." in ans):

                    continue

                data.append((q, ans))

            except:

                continue

        random.seed(seed)

        random.shuffle(data)

    elif cfg["type"] == "jsonl_eli5":

        with open(path, "r", encoding="utf-8") as f:

            lines = f.readlines()

        for line in lines:

            try:

                obj = json.loads(line)

                q = obj.get("title", "")

                ans_obj = obj.get("answers", {})

                ans = ans_obj.get("text", [])

                if q and ans:

                    data.append((q, ans))

            except:

                continue

        random.seed(seed)

        random.shuffle(data)

    elif cfg["type"] == "jsonl_gooaq":

        with open(cfg["split"], "r", encoding="utf-8") as f:

            splits = json.load(f)

        target_ids = set()

        for item in splits.get(split_type, []):

            if isinstance(item, list):

                target_ids.add(item[0])

            else:

                target_ids.add(item)

        with open(cfg["path"], "r", encoding="utf-8") as f:

            for line in f:

                try:

                    obj = json.loads(line)

                    if obj["id"] not in target_ids:

                        continue

                    q = obj.get("question")

                    ans = obj.get("short_answer")

                    if q and ans:

                        data.append((q, [ans]))

                except:

                    continue

        random.seed(seed)

        random.shuffle(data)

    elif cfg["type"] == "spider":

        records = []

        with open(path, "r", encoding="utf-8") as f:

            raw = f.read().strip()

        if raw:

            try:

                parsed = json.loads(raw)

                if isinstance(parsed, list):

                    records = parsed

                elif isinstance(parsed, dict):

                    records = [parsed]

            except Exception:

                for line in raw.splitlines():

                    line = line.strip()

                    if not line:

                        continue

                    try:

                        obj = json.loads(line)

                        records.append(obj)

                    except Exception:

                        continue

        for obj in records:

            q = obj.get("question")

            sql = obj.get("query")

            db_id = obj.get("db_id", "")

            if q and sql and db_id:

                data.append((q, [sql], {"db_id": db_id}))

        random.seed(seed)

        random.shuffle(data)

    if limit:

        data = data[:limit]

    return data


def robust_jsonl_parser(path, limit=None, dataset_name="Dataset"):

    data = []

    if not os.path.exists(path):

        log_progress(f"File not found: {path}")

        return []

    with open(path, "r", encoding="utf-8") as f:

        raw_lines = [f.readline() for _ in range(limit * 3 if limit else 5000)]

        raw_lines = [l for l in raw_lines if l.strip()]

    random.seed(42)

    random.shuffle(raw_lines)

    for line in raw_lines:

        if limit and len(data) >= limit:

            break

        try:

            obj = json.loads(line)

            q = obj.get("question") or obj.get("question_text") or obj.get("query")

            ans = (
                obj.get("answer")
                or obj.get("answers")
                or obj.get("long_answer_candidates")
            )

            if q and ans:

                if not isinstance(ans, list):

                    ans = [str(ans)]

                data.append((q, ans))

        except:

            continue

    return data


def unpack_sample(sample):

    if not isinstance(sample, (tuple, list)):

        return "", [], {}

    if len(sample) >= 3:

        q, ans, meta = sample[0], sample[1], sample[2]

        return q, ans, (meta if isinstance(meta, dict) else {})

    if len(sample) == 2:

        q, ans = sample

        return q, ans, {}

    return "", [], {}


def llm_judge(model, tokenizer, device, question, gt_list, prediction):

    if not prediction:

        return False

    clean_gts = [str(x).strip() for x in gt_list if x]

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
        f"You are an impartial judge. Compare the Candidate Answer with the Reference Answers.\n"
        f"Question: {question}\n"
        f"Reference Answers: [{refs_str}]\n"
        f"Candidate Answer: {prediction}\n\n"
        f"Task: Determine if the Candidate Answer contains the same core information/entity as any of the Reference Answers.\n"
        f"Output 'Yes' if they match conceptually, otherwise 'No'.\n"
        f"Judgment:"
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


def calculate_cost(in_tokens, out_tokens):

    return (in_tokens / 1_000_000 * COST_INPUT_PER_1M) + (
        out_tokens / 1_000_000 * COST_OUTPUT_PER_1M
    )


def safe_token_count(tokenizer, text):

    if not text:

        return 0

    try:

        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    except:

        return 0


def extract_local_tokens_from_result(res):

    if not isinstance(res, dict):

        return 0, 0

    try:

        local_in = int(res.get("local_input_tokens", 0) or 0)

    except:

        local_in = 0

    try:

        local_out = int(res.get("local_output_tokens", 0) or 0)

    except:

        local_out = 0

    return max(local_in, 0), max(local_out, 0)


def build_token_summary(
    total_count, cloud_input, cloud_output, total_input, total_output
):

    local_input = max(int(total_input) - int(cloud_input), 0)

    local_output = max(int(total_output) - int(cloud_output), 0)

    safe_count = max(int(total_count), 1)

    return {
        "local_input_tokens": int(local_input),
        "local_output_tokens": int(local_output),
        "cloud_input_tokens": int(cloud_input),
        "cloud_output_tokens": int(cloud_output),
        "total_input_tokens": int(total_input),
        "total_output_tokens": int(total_output),
        "avg_input_tokens_per_query": float(total_input) / safe_count,
        "avg_output_tokens_per_query": float(total_output) / safe_count,
    }


def evaluate_predictions_runtime(
    model, tokenizer, device, records, desc="Runtime Evaluation"
):

    total_correct = 0

    day_eval_stats = {}

    for rec in tqdm(records, desc=desc):

        day = int(rec.get("day", 0) or 0)

        day_stat = day_eval_stats.setdefault(day, {"correct": 0, "total": 0})

        day_stat["total"] += 1

        cached_correctness = rec.get("cached_correctness", None)

        if cached_correctness is not None:

            is_correct = bool(cached_correctness)

        else:

            is_correct = llm_judge(
                model,
                tokenizer,
                device,
                rec.get("question", ""),
                rec.get("gt_list", []),
                rec.get("prediction", ""),
            )

        if is_correct:

            total_correct += 1

            day_stat["correct"] += 1

    return total_correct, day_eval_stats


def save_question_prediction_pairs(output_path, records):

    parent = os.path.dirname(os.path.abspath(output_path))

    os.makedirs(parent, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:

        for rec in records:

            row = {
                "day": int(rec.get("day", 0) or 0),
                "question": str(rec.get("question", "")),
                "prediction": str(rec.get("prediction", "")),
                "route": str(rec.get("route", "")),
                "gt_list": rec.get("gt_list", []),
                "cached_correctness": rec.get("cached_correctness", None),
                "cloud_judge_correct": rec.get("cloud_judge_correct", None),
                "is_offloaded": bool(rec.get("is_offloaded", False)),
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(records)


def summarize_latency_distribution(values):

    if not values:

        return {
            "count": 0,
            "avg": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }

    arr = np.asarray(values, dtype=np.float64)

    return {
        "count": int(arr.size),
        "avg": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def summarize_scalar_distribution(values):

    if not values:

        return {
            "count": 0,
            "avg": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }

    arr = np.asarray(values, dtype=np.float64)

    return {
        "count": int(arr.size),
        "avg": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def summarize_index_internalization(index_obj):

    if index_obj is None or not hasattr(index_obj, "id_map"):

        return summarize_scalar_distribution([])

    vals = []

    for ex in index_obj.id_map.values():

        try:

            vals.append(float(getattr(ex, "internalization_score", 0.0) or 0.0))

        except Exception:

            vals.append(0.0)

    return summarize_scalar_distribution(vals)


def format_counter_with_ratio(counter_obj, total):

    if not counter_obj:

        return "N/A"

    safe_total = max(int(total), 1)

    parts = []

    for key in sorted(counter_obj.keys()):

        cnt = int(counter_obj.get(key, 0))

        parts.append(f"{key}={cnt} ({cnt / safe_total:.2%})")

    return ", ".join(parts)


def format_latency_seconds(sec, sec_digits=4, ms_digits=2):

    s = max(float(sec or 0.0), 0.0)

    return f"{s:.{sec_digits}f}s ({s * 1000.0:.{ms_digits}f}ms)"


def format_latency_pair(avg_sec, p95_sec):

    return f"{format_latency_seconds(avg_sec)} / {format_latency_seconds(p95_sec)}"


def build_policy_warmup_snapshot_path(dataset_name, warmup_days, eviction_policy):

    save_dir = os.path.abspath(os.path.join(current_dir, "..", "..", "saved_indices"))

    os.makedirs(save_dir, exist_ok=True)

    policy_tag = (eviction_policy.name if eviction_policy is not None else "NA").lower()

    retrieval_tag = str(RETRIEVAL_PROFILE).replace("/", "_")

    routing_tag = str(ROUTING_MODE).replace("/", "_")

    actual_init_index_size = INIT_INDEX_SIZE

    if dataset_name == "gooaq" and "GOOAQ_INIT_INDEX_SIZE" in globals():

        actual_init_index_size = GOOAQ_INIT_INDEX_SIZE

    filename = (
        f"warmup_noevict_{dataset_name}_{policy_tag}_init{actual_init_index_size}_"
        f"days{int(warmup_days)}_spd{int(SAMPLES_PER_DAY)}_"
        f"sim{similarity_threshold:.4f}_{retrieval_tag}_{routing_tag}.pkl"
    )

    return os.path.join(save_dir, filename)


def run_single_request_for_throughput(
    method,
    q,
    gt_list,
    query_meta,
    model,
    tokenizer,
    device,
    learner,
    mock_cloud,
    model_lock,
):

    begin = time.perf_counter()

    is_offloaded = False

    try:

        if method == "Edge-Only":

            prompt = f"System: Answer directly.\nQuestion: {q}\nAnswer:"

            with model_lock:

                inputs = tokenizer(prompt, return_tensors="pt").to(device)

                with torch.no_grad():

                    _ = model.generate(
                        **inputs,
                        max_new_tokens=32,
                        return_legacy_cache=True,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                    )

        elif method == "Cloud-Only":

            _ = mock_cloud.generate(q, query_meta=query_meta)

            m = mock_cloud.get_metrics(q, query_meta=query_meta)

            if THROUGHPUT_SIMULATE_CLOUD_LATENCY:

                time.sleep(float(m.get("latency", 0.0) or 0.0))

            is_offloaded = True

        elif method == "Our-System":

            with model_lock:

                res = learner.predict_pipeline(
                    q,
                    ground_truth=gt_list[0] if gt_list else "",
                    query_meta=query_meta,
                )

            if "cloud" in str(res.get("source", "")).lower():

                is_offloaded = True

                cloud_metrics = mock_cloud.get_metrics(q, query_meta=query_meta)

                if THROUGHPUT_SIMULATE_CLOUD_LATENCY:

                    time.sleep(float(cloud_metrics.get("latency", 0.0) or 0.0))

        else:

            return time.perf_counter() - begin, False, False

        return time.perf_counter() - begin, is_offloaded, True

    except Exception:

        return time.perf_counter() - begin, is_offloaded, False


def run_throughput_stress_test(
    dataset_name, method, test_data, model, tokenizer, device, learner, mock_cloud
):

    if not test_data:

        return {
            "mode": "throughput",
            "error": "empty test data",
            "concurrency_results": [],
        }

    sample_pool = test_data[: min(THROUGHPUT_SAMPLE_SIZE, len(test_data))]

    model_lock = threading.Lock()

    stress_results = {
        "mode": "throughput",
        "dataset": dataset_name,
        "method": method,
        "duration_sec": THROUGHPUT_DURATION_SEC,
        "warmup_sec": THROUGHPUT_WARMUP_SEC,
        "sample_pool_size": len(sample_pool),
        "simulate_cloud_latency": THROUGHPUT_SIMULATE_CLOUD_LATENCY,
        "concurrency_results": [],
    }

    for conc in THROUGHPUT_CONCURRENCY_LEVELS:

        log_progress(
            f"[Throughput] Start concurrency={conc}, duration={THROUGHPUT_DURATION_SEC}s"
        )

        stats_lock = threading.Lock()

        lat_s = []

        total_completed = 0

        total_failed = 0

        total_offloaded = 0

        idx_lock = threading.Lock()

        sample_idx = [0]

        warmup_end = time.perf_counter() + THROUGHPUT_WARMUP_SEC

        stop_time = warmup_end + THROUGHPUT_DURATION_SEC

        def get_next_sample():

            with idx_lock:

                i = sample_idx[0]

                sample_idx[0] = (sample_idx[0] + 1) % len(sample_pool)

            return sample_pool[i]

        def worker_loop():

            nonlocal total_completed, total_failed, total_offloaded

            while time.perf_counter() < stop_time:

                sample = get_next_sample()

                q, gt_list, query_meta = unpack_sample(sample)

                req_start = time.perf_counter()

                elapsed_s, is_offloaded, ok = run_single_request_for_throughput(
                    method,
                    q,
                    gt_list,
                    query_meta,
                    model,
                    tokenizer,
                    device,
                    learner,
                    mock_cloud,
                    model_lock,
                )

                req_end = time.perf_counter()

                if req_end < warmup_end:

                    continue

                observed_s = max(elapsed_s, req_end - req_start)

                with stats_lock:

                    if ok:

                        total_completed += 1

                        lat_s.append(observed_s)

                        if is_offloaded:

                            total_offloaded += 1

                    else:

                        total_failed += 1

        with ThreadPoolExecutor(max_workers=conc) as ex:

            futures = [ex.submit(worker_loop) for _ in range(conc)]

            for f in futures:

                f.result()

        latency_dist = summarize_latency_distribution(lat_s)

        effective_qps = total_completed / max(THROUGHPUT_DURATION_SEC, 1e-9)

        fail_rate = total_failed / max(total_completed + total_failed, 1)

        offload_rate = total_offloaded / max(total_completed, 1)

        conc_result = {
            "concurrency": conc,
            "completed_requests": total_completed,
            "failed_requests": total_failed,
            "effective_qps": effective_qps,
            "fail_rate": fail_rate,
            "offload_rate": offload_rate,
            "latency_s": latency_dist,
        }

        stress_results["concurrency_results"].append(conc_result)

        log_progress(
            "[Throughput] "
            f"C={conc} | QPS={effective_qps:.2f} | "
            f"p50={format_latency_seconds(latency_dist['p50'])} | "
            f"p95={format_latency_seconds(latency_dist['p95'])} | "
            f"p99={format_latency_seconds(latency_dist['p99'])} | "
            f"fail={fail_rate:.2%} | offload={offload_rate:.2%}"
        )

    return stress_results


def normalize_sql_prediction(prediction):

    if not prediction:

        return "select 1;"

    text = str(prediction).strip()

    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)

    if fence:

        text = fence.group(1).strip()

    text = re.sub(r"^\s*(sql|answer)\s*:\s*", "", text, flags=re.IGNORECASE)

    sql_start = re.search(
        r"\b(select|with|insert|update|delete)\b",
        text,
        flags=re.IGNORECASE,
    )

    if sql_start:

        text = text[sql_start.start() :].strip()

    else:

        candidate = ""

        for ln in text.splitlines():

            s = ln.strip()

            if re.match(
                r"^(select|with|insert|update|delete)\b", s, flags=re.IGNORECASE
            ):

                candidate = s

                break

        if candidate:

            text = candidate

        else:

            return "select 1;"

    if ";" in text:

        text = text.split(";", 1)[0].strip() + ";"

    else:

        text = text.strip() + ";"

    if not re.match(
        r"^(select|with|insert|update|delete)\b", text.strip(), flags=re.IGNORECASE
    ):

        return "select 1;"

    return text.strip()


def extract_spider_eval_metrics(stdout_text):

    metrics = {}

    if not stdout_text:

        return metrics

    for line in stdout_text.splitlines():

        raw = line.strip()

        if not raw:

            continue

        if raw.startswith("execution"):

            vals = re.findall(r"\d+\.\d+", raw)

            if vals:

                metrics["exec_all"] = float(vals[-1])

        if raw.startswith("exact match"):

            vals = re.findall(r"\d+\.\d+", raw)

            if vals:

                metrics["match_all"] = float(vals[-1])

    return metrics


def resolve_spider_database_dir(db_ids):

    candidates = [
        SQL_EVAL_DATABASE_DIR,
        os.path.join(DATA_ROOT, "spider", "database"),
        os.path.join(DATA_ROOT, "spider", "databases"),
    ]

    db_ids = [str(x).strip() for x in db_ids if str(x).strip()]

    sample_ids = db_ids[: min(20, len(db_ids))]

    best_dir = None

    best_hit = -1

    for c in candidates:

        c_abs = os.path.abspath(c)

        if not os.path.isdir(c_abs):

            continue

        if not sample_ids:

            return c_abs

        hit = 0

        for db_id in sample_ids:

            sqlite_path = os.path.join(c_abs, db_id, f"{db_id}.sqlite")

            if os.path.exists(sqlite_path):

                hit += 1

        if hit > best_hit:

            best_hit = hit

            best_dir = c_abs

    return best_dir


def find_missing_spider_sqlite(db_dir, db_ids):

    missing = []

    for db_id in sorted(set(str(x).strip() for x in db_ids if str(x).strip())):

        sqlite_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")

        if not os.path.exists(sqlite_path):

            missing.append(db_id)

    return missing


def run_spider_sql_evaluation(gold_path, pred_path, db_ids):

    eval_py = os.path.abspath(os.path.join(SQL_EVAL_DIR, "evaluation.py"))

    spider_cfg = DATASET_CONFIG.get("spider", {})

    table_file = spider_cfg.get("tables")

    gold_path = os.path.abspath(gold_path)

    pred_path = os.path.abspath(pred_path)

    db_dir = resolve_spider_database_dir(db_ids)

    table_file = os.path.abspath(table_file) if table_file else table_file

    if not os.path.exists(eval_py):

        return {"ok": False, "error": f"evaluation.py not found: {eval_py}"}

    if not db_dir or not os.path.exists(db_dir):

        return {
            "ok": False,
            "error": "no valid spider database dir found",
            "db_candidates": [
                os.path.abspath(SQL_EVAL_DATABASE_DIR),
                os.path.abspath(os.path.join(DATA_ROOT, "spider", "database")),
                os.path.abspath(os.path.join(DATA_ROOT, "spider", "databases")),
            ],
        }

    missing_db_ids = find_missing_spider_sqlite(db_dir, db_ids)

    if missing_db_ids:

        return {
            "ok": False,
            "error": f"missing sqlite files for {len(missing_db_ids)} db_id(s) in {db_dir}",
            "missing_db_ids_preview": missing_db_ids[:20],
            "db_dir": db_dir,
        }

    if SPIDER_EVAL_TYPE in ("all", "match") and (
        not table_file or not os.path.exists(table_file)
    ):

        return {"ok": False, "error": f"tables.json not found: {table_file}"}

    cmd = [
        sys.executable,
        eval_py,
        "--gold",
        gold_path,
        "--pred",
        pred_path,
        "--db",
        db_dir,
        "--etype",
        SPIDER_EVAL_TYPE,
    ]

    if SPIDER_EVAL_TYPE in ("all", "match"):

        cmd.extend(["--table", table_file])

    if SPIDER_EVAL_PLUG_VALUE:

        cmd.append("--plug_value")

    if SPIDER_EVAL_KEEP_DISTINCT:

        cmd.append("--keep_distinct")

    if SPIDER_EVAL_PROGRESS_BAR:

        cmd.append("--progress_bar_for_each_datapoint")

    try:

        proc = subprocess.run(
            cmd,
            cwd=SQL_EVAL_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    except Exception as e:

        return {"ok": False, "error": f"failed to run evaluation.py: {e}"}

    parsed = extract_spider_eval_metrics(proc.stdout)

    err_msg = None

    if proc.returncode != 0:

        stderr_preview = (proc.stderr or "").strip()

        stdout_preview = (proc.stdout or "").strip()

        if stderr_preview:

            err_msg = stderr_preview.splitlines()[-1]

        elif stdout_preview:

            err_msg = stdout_preview.splitlines()[-1]

        else:

            err_msg = f"evaluation.py exited with return code {proc.returncode}"

    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "command": " ".join(cmd),
        "db_dir": db_dir,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "error": err_msg,
        "metrics": parsed,
    }


def run_simulation(
    dataset_name,
    method,
    model,
    tokenizer,
    device,
    eviction_policy=None,
    run_days=None,
    enable_daily_slow_learning=True,
    disable_eviction=False,
    pre_evict_count=0,
    preload_index_path=None,
    save_index_snapshot_path=None,
    experiment_stage="regular",
):

    policy_name = eviction_policy.name if eviction_policy is not None else "N/A"

    effective_days = int(run_days) if run_days is not None else int(TEST_DAYS)

    effective_days = max(effective_days, 1)

    log_progress(
        f"\n>>> Running Experiment: Dataset={dataset_name}, Method={method}, Policy={policy_name}, "
        f"Stage={experiment_stage}, Days={effective_days}"
    )

    cfg = DATASET_CONFIG[dataset_name]

    actual_init_index_size = INIT_INDEX_SIZE

    if dataset_name == "gooaq" and "GOOAQ_INIT_INDEX_SIZE" in globals():

        actual_init_index_size = GOOAQ_INIT_INDEX_SIZE

    train_data = load_dataset_split(dataset_name, "train", limit=actual_init_index_size)

    total_test_needed = effective_days * SAMPLES_PER_DAY

    test_data = load_dataset_split(dataset_name, "test", limit=total_test_needed)

    if len(test_data) < total_test_needed:

        log_progress(
            f"Warning: Not enough test data ({len(test_data)} < {total_test_needed})"
        )

    if (
        dataset_name == "popqa_hotspot"
        and method == "Our-System"
        and EXPERIMENT_MODE == "e2e"
        and effective_days == 5
        and len(test_data) >= total_test_needed
    ):

        day_chunks = [
            test_data[i * SAMPLES_PER_DAY : (i + 1) * SAMPLES_PER_DAY]
            for i in range(effective_days)
        ]

        day_order = [1, 3, 4, 0, 2]

        reordered_days = []

        for old_day_idx in day_order:

            reordered_days.extend(day_chunks[old_day_idx])

        test_data = reordered_days

        log_progress(
            "[Data Reorder] popqa_hotspot 5-day slow-learning remap applied: "
            "new_day1/2/3/4/5 <- old_day2/4/5/1/3"
        )

    mock_cloud = MockCloudClient(dataset_name)

    learner = None

    if method == "Our-System":

        INDEX_SAVE_DIR = os.path.abspath(
            os.path.join(current_dir, "..", "..", "saved_indices")
        )

        index_filename = f"{similarity_threshold}index_{CURRENT_DATASET}_{actual_init_index_size}_kbci.pkl"

        default_index_path = os.path.join(INDEX_SAVE_DIR, index_filename)

        index_path = (
            os.path.abspath(preload_index_path)
            if preload_index_path
            else default_index_path
        )

        index = None

        if os.path.exists(index_path):

            if preload_index_path:

                log_progress(
                    f"Found preload index snapshot at {index_path}. Loading..."
                )

            else:

                log_progress(f"Found saved index at {index_path}. Loading...")

            original_stdout = sys.stdout

            sys.stdout = open(os.devnull, "w")

            try:

                index = OnlineClusterIndex.load_from_disk(
                    index_path,
                    similarity_threshold=similarity_threshold,
                    max_capacity=actual_init_index_size + EVICTION_BUFFER,
                    policy=eviction_policy,
                    kbci=True,
                    stopword_ratio_threshold=0.00004,
                    auto_rebuild=(not bool(preload_index_path)),
                )

            except Exception as e:

                log_progress(f"Error loading index: {e}")

                index = None

            sys.stdout = original_stdout

            if index:

                if disable_eviction:

                    no_evict_headroom = (
                        int(total_test_needed) + int(EVICTION_BUFFER) + 1024
                    )

                    index.max_capacity = int(index.total_exemplars) + max(
                        no_evict_headroom, 1
                    )

                else:

                    if int(pre_evict_count or 0) > 0:

                        index.max_capacity = int(pre_evict_count)

                    else:

                        index.max_capacity = int(index.total_exemplars) + int(
                            EVICTION_BUFFER
                        )

                if eviction_policy is not None:

                    index.policy = eviction_policy

                log_progress(f"[Success] Loaded Index. Size: {index.total_exemplars}")

                if disable_eviction:

                    log_progress(
                        f"[Capacity] No-eviction mode max_capacity set to {index.max_capacity} "
                        f"(size + {total_test_needed} + {EVICTION_BUFFER} + 1024)"
                    )

                else:

                    if int(pre_evict_count or 0) > 0:

                        log_progress(
                            f"[Capacity] Pre-eval target max_capacity set to {index.max_capacity} "
                            f"(target retain capacity before pre-evict)"
                        )

                    else:

                        log_progress(
                            f"[Capacity] Dynamic max_capacity set to {index.max_capacity} (size + {EVICTION_BUFFER})"
                        )

            else:

                log_progress(
                    "[CRITICAL] Index exists but failed to load. DO NOT REBUILD 500K SAMPLES!"
                )

                sys.exit(1)

        elif preload_index_path:

            log_progress(f"[CRITICAL] Preload index snapshot not found: {index_path}")

            sys.exit(1)

        if index is None:

            log_progress(
                "No saved index found or load failed. Initializing and building new index..."
            )

            cache = ExemplarCache()

            index = OnlineClusterIndex(
                cache,
                similarity_threshold=similarity_threshold,
                max_capacity=(
                    actual_init_index_size + total_test_needed + EVICTION_BUFFER + 1000
                    if disable_eviction
                    else actual_init_index_size + total_test_needed + 1000
                ),
                policy=eviction_policy,
                kbci=True,
            )

            if cfg["type"] in ["jsonl_single", "jsonl_gooaq"]:

                path = cfg["path"]

            else:

                path = cfg["train"]

            log_progress(f"Loading Train Data from: {path}")

            index_data = train_data

            index_data_clean = []

            for item in index_data:

                q, ans_list, _ = unpack_sample(item)

                canonical = ans_list[0] if ans_list else ""

                if q and canonical:

                    index_data_clean.append((q, canonical))

            log_progress(f"Building Index with {len(index_data_clean)} samples...")

            original_stdout = sys.stdout

            sys.stdout = open(os.devnull, "w")

            index.build_from_dataset_fast(
                index_data_clean, model, tokenizer, device, batch_size=8
            )

            sys.stdout = original_stdout

            log_progress(f"[Init] Index Build Complete. Size: {index.total_exemplars}")

            index.save_to_disk(index_path)

        bridge_size = len(index.keyword_bridge)

        total_tokens = index.total_tokens_seen

        log_progress(
            f"[KBCI Stats] Total Tokens Seen: {total_tokens}, Bridge Keys: {bridge_size}"
        )

        if bridge_size == 0 and total_tokens > 0:

            log_progress(
                "[Warning] Bridge is empty! Threshold might be too strict or data too small."
            )

        pre_evict_count = max(int(pre_evict_count or 0), 0)

        if pre_evict_count > 0:

            target_capacity = max(pre_evict_count, 1)

            current_size = int(index.total_exemplars)

            target_evict = max(current_size - target_capacity, 0)

            if target_evict > 0:

                before_size = int(index.total_exemplars)

                removed_items = index._evict_exemplars(num_to_evict=target_evict)

                after_size = int(index.total_exemplars)

                log_progress(
                    f"[Pre-Evict] policy={index.policy.name}, target_capacity={target_capacity}, "
                    f"applied={len(removed_items)}, size: {before_size} -> {after_size}"
                )

            else:

                log_progress(
                    f"[Pre-Evict] Skip. current_size={current_size} already <= target_capacity={target_capacity}"
                )

            index.max_capacity = int(target_capacity)

            log_progress(
                f"[Capacity] After pre-evict, max_capacity fixed at {index.max_capacity}"
            )

        log_progress(
            f"[Retrieval Config] profile={RETRIEVAL_PROFILE}, "
            f"semantic={ROUTER_USE_SEMANTIC_PATH}, keyword={ROUTER_USE_KEYWORD_PATH}, "
            f"bm25_pool={BM25_CANDIDATE_POOL_SIZE}, hybrid_dense_weight={HYBRID_DENSE_WEIGHT}"
        )

        router = QueryRouter(
            index,
            max_k=17,
            use_semantic_path=ROUTER_USE_SEMANTIC_PATH,
            use_keyword_path=ROUTER_USE_KEYWORD_PATH,
            routing_mode=ROUTING_MODE,
            target_offload_rate=TARGET_OFFLOAD_RATE,
            ppl_offload_threshold=PPL_OFFLOAD_THRESHOLD,
            retrieval_profile=RETRIEVAL_PROFILE,
            bm25_candidate_pool_size=BM25_CANDIDATE_POOL_SIZE,
            hybrid_dense_weight=HYBRID_DENSE_WEIGHT,
        )

        sql_prompt_generator = None

        if dataset_name == "spider":

            tables_path = cfg.get("tables")

            if tables_path:

                sql_prompt_generator = SQLPromptGenerator(tables_path)

        assembler = QueryAssembler(sql_prompt_generator=sql_prompt_generator)

        learner = FastLearner(model, tokenizer, index, router, assembler)

        learner.cloud_client = mock_cloud

        learner.cloud_use_icl = False

    if EXPERIMENT_MODE == "throughput":

        throughput_result = run_throughput_stress_test(
            dataset_name=dataset_name,
            method=method,
            test_data=test_data,
            model=model,
            tokenizer=tokenizer,
            device=device,
            learner=learner,
            mock_cloud=mock_cloud,
        )

        return throughput_result

    grand_metrics = {
        "total_correct": 0,
        "total_latency": 0.0,
        "total_cost": 0.0,
        "total_offload": 0,
        "total_count": 0,
        "cloud_input_tokens": 0,
        "cloud_output_tokens": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "core_response_latency_values": [],
        "query_embedding_values": [],
        "routing_values": [],
        "branch_execution_values": [],
        "index_insertion_values": [],
        "branch_detail_values": init_branch_detail_values(),
        "eviction_total_time_s": 0.0,
        "eviction_total_calls": 0,
        "eviction_total_items": 0,
    }

    results = {
        "dataset": dataset_name,
        "method": method,
        "stage": experiment_stage,
        "run_days": effective_days,
        "enable_daily_slow_learning": bool(enable_daily_slow_learning),
        "disable_eviction": bool(disable_eviction),
        "pre_evict_count": int(pre_evict_count or 0),
        "preload_index_path": (
            os.path.abspath(preload_index_path) if preload_index_path else None
        ),
        "days": [],
        "overall": {},
    }

    safe_method = method.replace(" ", "_").replace("/", "_")

    prediction_dump_file = os.path.join(
        LOG_DIR, f"{timestamp}_{dataset_name}_{safe_method}_predictions.jsonl"
    )

    results["prediction_dump_file"] = prediction_dump_file

    spider_eval_records = []

    prediction_dump_records = []

    daily_metrics_records = []

    curr_ptr = 0

    for day in range(1, effective_days + 1):

        day_batch = test_data[curr_ptr : curr_ptr + SAMPLES_PER_DAY]

        curr_ptr += SAMPLES_PER_DAY

        if not day_batch:

            break

        log_progress(f"  Day {day}: Processing {len(day_batch)} queries...")

        day_metrics = {
            "day": day,
            "correct_count": 0,
            "total_latency": 0.0,
            "total_cost": 0.0,
            "offload_count": 0,
            "total_count": len(day_batch),
            "cloud_input_tokens": 0,
            "cloud_output_tokens": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "core_response_latency_values": [],
            "query_embedding_values": [],
            "routing_values": [],
            "branch_execution_values": [],
            "index_insertion_values": [],
            "branch_detail_values": init_branch_detail_values(),
            "eviction_total_time_s": 0.0,
            "eviction_total_calls": 0,
            "eviction_total_items": 0,
        }

        day_eval_records = []

        day_eviction_start = get_eviction_timing_snapshot(
            getattr(learner, "index", None)
            if method == "Our-System" and learner is not None
            else None
        )

        day_diag = None

        if method == "Our-System" and ENABLE_MIN_DIAGNOSTICS:

            day_diag = {
                "query_i_values": [],
                "route_decision_counts": Counter(),
                "source_group_counts": Counter(),
                "low_i_count": 0,
                "cache_miss_pred_count": 0,
            }

        for sample in tqdm(day_batch, desc=f"Day {day}"):

            q, gt_list, query_meta = unpack_sample(sample)

            pred_ans = ""

            latency = 0.0

            cost = 0.0

            is_offloaded = False

            cached_correctness = None

            local_input_tokens = 0

            local_output_tokens = 0

            cloud_input_tokens = 0

            cloud_output_tokens = 0

            core_response_latency = 0.0

            query_embedding = 0.0

            routing = 0.0

            branch_execution = 0.0

            index_insertion = 0.0

            branch_detail = {k: 0.0 for k in BRANCH_DETAIL_KEYS}

            route = ""

            if method == "Edge-Only":

                prompt = f"System: Answer directly.\nQuestion: {q}\nAnswer:"

                inputs = tokenizer(prompt, return_tensors="pt").to(device)

                with torch.no_grad():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=32,
                        return_legacy_cache=True,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                    )

                pred_ans = tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
                ).strip()

                local_input_tokens = int(inputs.input_ids.shape[1])

                local_output_tokens = int(
                    outputs[0].shape[0] - inputs.input_ids.shape[1]
                )

                route = "edge"

            elif method == "Cloud-Only":

                pred_ans = mock_cloud.generate(q, query_meta=query_meta)

                metrics = mock_cloud.get_metrics(q, query_meta=query_meta)

                cost = calculate_cost(metrics["input_tokens"], metrics["output_tokens"])

                is_offloaded = True

                cached_correctness = metrics["judge_correct"]

                cloud_input_tokens = int(metrics.get("input_tokens", 0) or 0)

                cloud_output_tokens = int(metrics.get("output_tokens", 0) or 0)

                route = "cloud"

            elif method == "Our-System":

                res = learner.predict_pipeline(
                    q, ground_truth=gt_list[0] if gt_list else "", query_meta=query_meta
                )

                core_response_latency = float(
                    res.get("core_response_latency", 0.0) or 0.0
                )

                latency_breakdown = res.get("latency_breakdown", {}) or {}

                query_embedding = float(
                    latency_breakdown.get("query_embedding", 0.0) or 0.0
                )

                routing = float(latency_breakdown.get("routing", 0.0) or 0.0)

                branch_execution = float(
                    latency_breakdown.get("branch_execution", 0.0) or 0.0
                )

                index_insertion = float(
                    latency_breakdown.get("index_insertion", 0.0) or 0.0
                )

                branch_detail = extract_branch_detail(latency_breakdown)

                route = str(res.get("source", "") or "")

                if "cloud" in res["source"].lower():

                    is_offloaded = True

                    cloud_metrics = mock_cloud.get_metrics(q, query_meta=query_meta)

                    cost = calculate_cost(
                        cloud_metrics["input_tokens"], cloud_metrics["output_tokens"]
                    )

                    cached_correctness = cloud_metrics["judge_correct"]

                    cloud_input_tokens = int(cloud_metrics.get("input_tokens", 0) or 0)

                    cloud_output_tokens = int(
                        cloud_metrics.get("output_tokens", 0) or 0
                    )

                    cloud_latency = float(cloud_metrics.get("latency", 0.0) or 0.0)

                    core_response_latency += cloud_latency

                    branch_execution += cloud_latency

                    branch_detail["cloud_generate"] += cloud_latency

                else:

                    cost = 0.0

                pred_ans = res["answer"]

                local_input_tokens, local_output_tokens = (
                    extract_local_tokens_from_result(res)
                )

                if day_diag is not None:

                    q_i = float(
                        (res.get("metrics", {}) or {}).get("I_query", 0.0) or 0.0
                    )

                    day_diag["query_i_values"].append(q_i)

                    if q_i < DIAG_LOW_I_THRESHOLD:

                        day_diag["low_i_count"] += 1

                    route_decision = str(res.get("route_decision", "") or "")

                    if route_decision:

                        day_diag["route_decision_counts"][route_decision] += 1

                    source_group = "cloud" if "cloud" in route.lower() else "edge"

                    day_diag["source_group_counts"][source_group] += 1

                    if "error: cache miss" in str(pred_ans).lower():

                        day_diag["cache_miss_pred_count"] += 1

            day_eval_records.append(
                {
                    "day": day,
                    "question": q,
                    "gt_list": gt_list,
                    "prediction": pred_ans,
                    "cached_correctness": cached_correctness,
                }
            )

            prediction_dump_records.append(
                {
                    "day": day,
                    "question": q,
                    "prediction": pred_ans,
                    "route": route,
                    "gt_list": gt_list,
                    "cached_correctness": cached_correctness,
                    "cloud_judge_correct": cached_correctness,
                    "is_offloaded": is_offloaded,
                }
            )

            if dataset_name == "spider":

                db_id = str(query_meta.get("db_id", "")).strip()

                gold_sql = str(gt_list[0]).strip() if gt_list else ""

                pred_sql = normalize_sql_prediction(pred_ans)

                spider_eval_records.append(
                    {"db_id": db_id, "gold_sql": gold_sql, "pred_sql": pred_sql}
                )

            day_metrics["total_latency"] += core_response_latency

            day_metrics["total_cost"] += cost

            if is_offloaded:

                day_metrics["offload_count"] += 1

            day_metrics["cloud_input_tokens"] += cloud_input_tokens

            day_metrics["cloud_output_tokens"] += cloud_output_tokens

            day_metrics["total_input_tokens"] += local_input_tokens + cloud_input_tokens

            day_metrics["total_output_tokens"] += (
                local_output_tokens + cloud_output_tokens
            )

            day_metrics["core_response_latency_values"].append(core_response_latency)

            day_metrics["query_embedding_values"].append(query_embedding)

            day_metrics["routing_values"].append(routing)

            day_metrics["branch_execution_values"].append(branch_execution)

            day_metrics["index_insertion_values"].append(index_insertion)

            for detail_key in BRANCH_DETAIL_KEYS:

                day_metrics["branch_detail_values"][detail_key].append(
                    branch_detail[detail_key]
                )

        eval_model = (
            learner.model if (method == "Our-System" and learner is not None) else model
        )

        eval_tokenizer = (
            learner.tokenizer
            if (method == "Our-System" and learner is not None)
            else tokenizer
        )

        eval_device = next(eval_model.parameters()).device

        day_correct, _ = evaluate_predictions_runtime(
            eval_model,
            eval_tokenizer,
            eval_device,
            day_eval_records,
            desc=f"Day {day} Pre-SlowLearn Eval",
        )

        day_metrics["correct_count"] = int(day_correct)

        grand_metrics["total_correct"] += int(day_correct)

        log_progress(
            f"  Day {day}: Pre-SlowLearn Eval Correct={day_metrics['correct_count']}/{day_metrics['total_count']}"
        )

        if method == "Our-System":

            if day_diag is not None:

                q_i_dist = summarize_scalar_distribution(day_diag["query_i_values"])

                day_total = int(day_metrics.get("total_count", 0) or 0)

                low_i_rate = day_diag["low_i_count"] / max(q_i_dist["count"], 1)

                log_progress(
                    f"[Diag][Day {day}] Query-I: count={q_i_dist['count']}, "
                    f"avg={q_i_dist['avg']:.4f}, p10={q_i_dist['p10']:.4f}, "
                    f"p50={q_i_dist['p50']:.4f}, p90={q_i_dist['p90']:.4f}, "
                    f"low(<{DIAG_LOW_I_THRESHOLD:.2f})={low_i_rate:.2%}"
                )

                log_progress(
                    f"[Diag][Day {day}] RouteDecision: "
                    f"{format_counter_with_ratio(day_diag['route_decision_counts'], day_total)}"
                )

                log_progress(
                    f"[Diag][Day {day}] SourceGroup: "
                    f"{format_counter_with_ratio(day_diag['source_group_counts'], day_total)}"
                )

                log_progress(
                    f"[Diag][Day {day}] CacheMissPred: {day_diag['cache_miss_pred_count']} / {day_total} "
                    f"({day_diag['cache_miss_pred_count'] / max(day_total, 1):.2%})"
                )

                pre_slow_i = summarize_index_internalization(
                    getattr(learner, "index", None)
                )

                log_progress(
                    f"[Diag][Day {day}] Index-I Before SlowLearn: "
                    f"count={pre_slow_i['count']}, avg={pre_slow_i['avg']:.4f}, "
                    f"p10={pre_slow_i['p10']:.4f}, p50={pre_slow_i['p50']:.4f}, p90={pre_slow_i['p90']:.4f}"
                )

            if enable_daily_slow_learning:

                log_progress(f"  Day {day}: Running Slow Learning...")

                learner.slow_learner.optimize_pipeline(
                    epochs=1,
                    learning_rate=2e-5,
                    max_train_samples=DAILY_SLOW_LEARN_MAX_SAMPLES,
                )

                try:

                    learner.model = learner.slow_learner.model

                    learner.model.eval()

                except Exception as e:

                    log_progress(
                        f"[Fix] Warning: failed to sync FastLearner model after slow learning: {e}"
                    )

                if day_diag is not None:

                    post_slow_i = summarize_index_internalization(
                        getattr(learner, "index", None)
                    )

                    log_progress(
                        f"[Diag][Day {day}] Index-I After SlowLearn: "
                        f"count={post_slow_i['count']}, avg={post_slow_i['avg']:.4f}, "
                        f"p10={post_slow_i['p10']:.4f}, p50={post_slow_i['p50']:.4f}, p90={post_slow_i['p90']:.4f}"
                    )

                    same_model_ref = getattr(learner, "model", None) is getattr(
                        learner.slow_learner, "model", None
                    )

                    log_progress(
                        f"[Diag][Day {day}] ModelRef FastLearner==SlowLearner: {same_model_ref}"
                    )

            else:

                log_progress(
                    f"  Day {day}: Slow Learning skipped (daytime-only evaluation mode)."
                )

        day_eviction_end = get_eviction_timing_snapshot(
            getattr(learner, "index", None)
            if method == "Our-System" and learner is not None
            else None
        )

        day_eviction_delta = diff_eviction_timing(day_eviction_end, day_eviction_start)

        day_metrics["eviction_total_time_s"] = day_eviction_delta["total_time_s"]

        day_metrics["eviction_total_calls"] = day_eviction_delta["total_calls"]

        day_metrics["eviction_total_items"] = day_eviction_delta["total_items"]

        log_progress(
            f"  Day {day} Eviction Timing: "
            f"total={format_latency_seconds(day_eviction_delta['total_time_s'])}, "
            f"items={day_eviction_delta['total_items']}, calls={day_eviction_delta['total_calls']}, "
            f"avg/item={format_latency_seconds(day_eviction_delta['avg_time_per_item_s'])}, "
            f"avg/call={format_latency_seconds(day_eviction_delta['avg_time_per_call_s'])}"
        )

        grand_metrics["total_latency"] += day_metrics["total_latency"]

        grand_metrics["total_cost"] += day_metrics["total_cost"]

        grand_metrics["total_offload"] += day_metrics["offload_count"]

        grand_metrics["total_count"] += day_metrics["total_count"]

        grand_metrics["cloud_input_tokens"] += day_metrics["cloud_input_tokens"]

        grand_metrics["cloud_output_tokens"] += day_metrics["cloud_output_tokens"]

        grand_metrics["total_input_tokens"] += day_metrics["total_input_tokens"]

        grand_metrics["total_output_tokens"] += day_metrics["total_output_tokens"]

        grand_metrics["core_response_latency_values"].extend(
            day_metrics["core_response_latency_values"]
        )

        grand_metrics["query_embedding_values"].extend(
            day_metrics["query_embedding_values"]
        )

        grand_metrics["routing_values"].extend(day_metrics["routing_values"])

        grand_metrics["branch_execution_values"].extend(
            day_metrics["branch_execution_values"]
        )

        grand_metrics["index_insertion_values"].extend(
            day_metrics["index_insertion_values"]
        )

        grand_metrics["eviction_total_time_s"] += day_metrics["eviction_total_time_s"]

        grand_metrics["eviction_total_calls"] += day_metrics["eviction_total_calls"]

        grand_metrics["eviction_total_items"] += day_metrics["eviction_total_items"]

        for detail_key in BRANCH_DETAIL_KEYS:

            grand_metrics["branch_detail_values"][detail_key].extend(
                day_metrics["branch_detail_values"][detail_key]
            )

        daily_metrics_records.append(day_metrics)

    dumped_count = save_question_prediction_pairs(
        prediction_dump_file, prediction_dump_records
    )

    log_progress(
        f"[Prediction Dump] Saved {dumped_count} records to: {prediction_dump_file}"
    )

    results["prediction_dump_count"] = dumped_count

    for day_metrics in daily_metrics_records:

        day = int(day_metrics.get("day", 0) or 0)

        day_total_count = int(day_metrics.get("total_count", 0) or 0)

        day_core_dist = summarize_latency_distribution(
            day_metrics["core_response_latency_values"]
        )

        day_embed_dist = summarize_latency_distribution(
            day_metrics["query_embedding_values"]
        )

        day_route_dist = summarize_latency_distribution(day_metrics["routing_values"])

        day_branch_dist = summarize_latency_distribution(
            day_metrics["branch_execution_values"]
        )

        day_index_insert_dist = summarize_latency_distribution(
            day_metrics["index_insertion_values"]
        )

        day_token_summary = build_token_summary(
            day_total_count,
            day_metrics["cloud_input_tokens"],
            day_metrics["cloud_output_tokens"],
            day_metrics["total_input_tokens"],
            day_metrics["total_output_tokens"],
        )

        day_branch_detail_dist = {
            key: summarize_latency_distribution(
                day_metrics["branch_detail_values"][key]
            )
            for key in BRANCH_DETAIL_KEYS
        }

        day_eviction_stats = {
            "total_eviction_time_s": float(
                day_metrics.get("eviction_total_time_s", 0.0) or 0.0
            ),
            "eviction_calls": int(day_metrics.get("eviction_total_calls", 0) or 0),
            "eviction_items": int(day_metrics.get("eviction_total_items", 0) or 0),
        }

        day_eviction_stats["avg_time_per_eviction_s"] = day_eviction_stats[
            "total_eviction_time_s"
        ] / max(day_eviction_stats["eviction_items"], 1)

        day_eviction_stats["avg_time_per_call_s"] = day_eviction_stats[
            "total_eviction_time_s"
        ] / max(day_eviction_stats["eviction_calls"], 1)

        summary = {
            "day": day,
            "accuracy": day_metrics["correct_count"] / day_total_count,
            "avg_latency": day_metrics["total_latency"] / day_total_count,
            "total_cost": day_metrics["total_cost"],
            "offload_rate": day_metrics["offload_count"] / day_total_count,
            "eviction_timing": day_eviction_stats,
            "tokens": day_token_summary,
            "core_response_latency": day_core_dist,
            "latency_breakdown": {
                "query_embedding": day_embed_dist,
                "routing": day_route_dist,
                "branch_execution": day_branch_dist,
                "branch_execution_detail": day_branch_detail_dist,
                "index_insertion": day_index_insert_dist,
            },
        }

        results["days"].append(summary)

        log_progress(
            f"  Day {day} Result: Acc={summary['accuracy']:.2%}, Cost=${summary['total_cost']:.4f}, Offload={summary['offload_rate']:.2%}"
        )

        log_progress(
            "    Core Latency: "
            f"avg={format_latency_seconds(day_core_dist['avg'])}, "
            f"p50={format_latency_seconds(day_core_dist['p50'])}, "
            f"p95={format_latency_seconds(day_core_dist['p95'])}, "
            f"p99={format_latency_seconds(day_core_dist['p99'])}"
        )

        log_progress(
            "    Breakdown Avg: "
            f"emb={format_latency_seconds(day_embed_dist['avg'])}, "
            f"route={format_latency_seconds(day_route_dist['avg'])}, "
            f"branch={format_latency_seconds(day_branch_dist['avg'])}, "
            f"insert={format_latency_seconds(day_index_insert_dist['avg'])}"
        )

        log_progress(
            "    Branch Detail Avg/P95: "
            f"retrieval={format_latency_pair(day_branch_detail_dist['retrieval']['avg'], day_branch_detail_dist['retrieval']['p95'])}, "
            f"assemble_icl={format_latency_pair(day_branch_detail_dist['assemble_icl']['avg'], day_branch_detail_dist['assemble_icl']['p95'])}, "
            f"infer_generate={format_latency_pair(day_branch_detail_dist['local_infer_generate']['avg'], day_branch_detail_dist['local_infer_generate']['p95'])}, "
            f"infer_score={format_latency_pair(day_branch_detail_dist['local_infer_score']['avg'], day_branch_detail_dist['local_infer_score']['p95'])}, "
            f"cloud_gen={format_latency_pair(day_branch_detail_dist['cloud_generate']['avg'], day_branch_detail_dist['cloud_generate']['p95'])}, "
            f"loss={format_latency_pair(day_branch_detail_dist['loss_compute']['avg'], day_branch_detail_dist['loss_compute']['p95'])}"
        )

        log_progress(
            "    Tokens: "
            f"local(in/out)={day_token_summary['local_input_tokens']}/{day_token_summary['local_output_tokens']}, "
            f"cloud(in/out)={day_token_summary['cloud_input_tokens']}/{day_token_summary['cloud_output_tokens']}, "
            f"total(in/out)={day_token_summary['total_input_tokens']}/{day_token_summary['total_output_tokens']}, "
            f"avg(in/out)={day_token_summary['avg_input_tokens_per_query']:.2f}/{day_token_summary['avg_output_tokens_per_query']:.2f}"
        )

        log_progress(
            "    Eviction Timing: "
            f"total={format_latency_seconds(day_eviction_stats['total_eviction_time_s'])}, "
            f"items={day_eviction_stats['eviction_items']}, calls={day_eviction_stats['eviction_calls']}, "
            f"avg/item={format_latency_seconds(day_eviction_stats['avg_time_per_eviction_s'])}, "
            f"avg/call={format_latency_seconds(day_eviction_stats['avg_time_per_call_s'])}"
        )

    if grand_metrics["total_count"] > 0:

        total_count = int(grand_metrics["total_count"] or 0)

        overall_core_dist = summarize_latency_distribution(
            grand_metrics["core_response_latency_values"]
        )

        overall_embed_dist = summarize_latency_distribution(
            grand_metrics["query_embedding_values"]
        )

        overall_route_dist = summarize_latency_distribution(
            grand_metrics["routing_values"]
        )

        overall_branch_dist = summarize_latency_distribution(
            grand_metrics["branch_execution_values"]
        )

        overall_index_insert_dist = summarize_latency_distribution(
            grand_metrics["index_insertion_values"]
        )

        overall_token_summary = build_token_summary(
            total_count,
            grand_metrics["cloud_input_tokens"],
            grand_metrics["cloud_output_tokens"],
            grand_metrics["total_input_tokens"],
            grand_metrics["total_output_tokens"],
        )

        overall_branch_detail_dist = {
            key: summarize_latency_distribution(
                grand_metrics["branch_detail_values"][key]
            )
            for key in BRANCH_DETAIL_KEYS
        }

        overall_eviction_timing = {
            "total_eviction_time_s": float(
                grand_metrics.get("eviction_total_time_s", 0.0) or 0.0
            ),
            "eviction_calls": int(grand_metrics.get("eviction_total_calls", 0) or 0),
            "eviction_items": int(grand_metrics.get("eviction_total_items", 0) or 0),
        }

        overall_eviction_timing["avg_time_per_eviction_s"] = overall_eviction_timing[
            "total_eviction_time_s"
        ] / max(overall_eviction_timing["eviction_items"], 1)

        overall_eviction_timing["avg_time_per_call_s"] = overall_eviction_timing[
            "total_eviction_time_s"
        ] / max(overall_eviction_timing["eviction_calls"], 1)

        overall = {
            "accuracy": grand_metrics["total_correct"] / total_count,
            "avg_latency": grand_metrics["total_latency"] / total_count,
            "total_cost": grand_metrics["total_cost"],
            "offload_rate": grand_metrics["total_offload"] / total_count,
            "total_samples": total_count,
            "eviction_timing": overall_eviction_timing,
            "cloud_input_tokens": grand_metrics["cloud_input_tokens"],
            "cloud_output_tokens": grand_metrics["cloud_output_tokens"],
            "total_input_tokens": grand_metrics["total_input_tokens"],
            "total_output_tokens": grand_metrics["total_output_tokens"],
            "tokens": overall_token_summary,
            "core_response_latency": overall_core_dist,
            "latency_breakdown": {
                "query_embedding": overall_embed_dist,
                "routing": overall_route_dist,
                "branch_execution": overall_branch_dist,
                "branch_execution_detail": overall_branch_detail_dist,
                "index_insertion": overall_index_insert_dist,
            },
        }

        results["overall"] = overall

        log_progress(f"\n{'*'*20} EXPERIMENT OVERALL SUMMARY {'*'*20}")

        log_progress(f"  Dataset    : {dataset_name}")

        log_progress(f"  Method     : {method}")

        log_progress(f"  Total Qs   : {overall['total_samples']}")

        log_progress(f"  Final Acc  : {overall['accuracy']:.2%}")

        log_progress(f"  Avg Latency: {format_latency_seconds(overall['avg_latency'])}")

        log_progress(f"  Total Cost : ${overall['total_cost']:.4f}")

        log_progress(f"  Avg Offload: {overall['offload_rate']:.2%}")

        log_progress(
            "  Eviction Timing: "
            f"total={format_latency_seconds(overall_eviction_timing['total_eviction_time_s'])}, "
            f"items={overall_eviction_timing['eviction_items']}, calls={overall_eviction_timing['eviction_calls']}, "
            f"avg/item={format_latency_seconds(overall_eviction_timing['avg_time_per_eviction_s'])}, "
            f"avg/call={format_latency_seconds(overall_eviction_timing['avg_time_per_call_s'])}"
        )

        log_progress(f"  Cloud Input Tokens: {overall['cloud_input_tokens']}")

        log_progress(f"  Cloud Output Tokens: {overall['cloud_output_tokens']}")

        log_progress(f"  Total Input Tokens: {overall['total_input_tokens']}")

        log_progress(f"  Total Output Tokens: {overall['total_output_tokens']}")

        log_progress(
            "  Token Breakdown: "
            f"local(in/out)={overall_token_summary['local_input_tokens']}/{overall_token_summary['local_output_tokens']}, "
            f"cloud(in/out)={overall_token_summary['cloud_input_tokens']}/{overall_token_summary['cloud_output_tokens']}, "
            f"avg(in/out)={overall_token_summary['avg_input_tokens_per_query']:.2f}/{overall_token_summary['avg_output_tokens_per_query']:.2f}"
        )

        log_progress(
            "  Core Latency: "
            f"avg={format_latency_seconds(overall_core_dist['avg'])}, "
            f"p50={format_latency_seconds(overall_core_dist['p50'])}, "
            f"p95={format_latency_seconds(overall_core_dist['p95'])}, "
            f"p99={format_latency_seconds(overall_core_dist['p99'])}"
        )

        log_progress(
            "  Breakdown Avg: "
            f"emb={format_latency_seconds(overall_embed_dist['avg'])}, "
            f"route={format_latency_seconds(overall_route_dist['avg'])}, "
            f"branch={format_latency_seconds(overall_branch_dist['avg'])}, "
            f"insert={format_latency_seconds(overall_index_insert_dist['avg'])}"
        )

        log_progress(
            "  Branch Detail Avg/P95: "
            f"retrieval={format_latency_pair(overall_branch_detail_dist['retrieval']['avg'], overall_branch_detail_dist['retrieval']['p95'])}, "
            f"assemble_icl={format_latency_pair(overall_branch_detail_dist['assemble_icl']['avg'], overall_branch_detail_dist['assemble_icl']['p95'])}, "
            f"infer_generate={format_latency_pair(overall_branch_detail_dist['local_infer_generate']['avg'], overall_branch_detail_dist['local_infer_generate']['p95'])}, "
            f"infer_score={format_latency_pair(overall_branch_detail_dist['local_infer_score']['avg'], overall_branch_detail_dist['local_infer_score']['p95'])}, "
            f"cloud_gen={format_latency_pair(overall_branch_detail_dist['cloud_generate']['avg'], overall_branch_detail_dist['cloud_generate']['p95'])}, "
            f"loss={format_latency_pair(overall_branch_detail_dist['loss_compute']['avg'], overall_branch_detail_dist['loss_compute']['p95'])}"
        )

        log_progress(f"{'*'*60}\n")

    if dataset_name == "spider" and SPIDER_EVAL_ENABLED:

        spider_eval_dir = os.path.join(LOG_DIR, "spider_eval")

        os.makedirs(spider_eval_dir, exist_ok=True)

        safe_method = method.replace(" ", "_").replace("/", "_")

        gold_path = os.path.join(spider_eval_dir, f"{timestamp}_{safe_method}_gold.txt")

        pred_path = os.path.join(spider_eval_dir, f"{timestamp}_{safe_method}_pred.txt")

        valid_records = []

        for rec in spider_eval_records:

            db_id = str(rec.get("db_id", "")).strip()

            gold_sql = (
                str(rec.get("gold_sql", ""))
                .replace("\n", " ")
                .replace("\t", " ")
                .strip()
            )

            pred_sql = (
                str(rec.get("pred_sql", ""))
                .replace("\n", " ")
                .replace("\t", " ")
                .strip()
            )

            if db_id and gold_sql:

                valid_records.append(
                    {"db_id": db_id, "gold_sql": gold_sql, "pred_sql": pred_sql}
                )

        with open(gold_path, "w", encoding="utf-8") as fg, open(
            pred_path, "w", encoding="utf-8"
        ) as fp:

            for rec in valid_records:

                fg.write(f"{rec['gold_sql']}\t{rec['db_id']}\n")

                fp.write(f"{rec['pred_sql']}\n")

        log_progress(f"[Spider Eval] Gold saved to: {gold_path}")

        log_progress(f"[Spider Eval] Pred saved to: {pred_path}")

        eval_result = run_spider_sql_evaluation(
            gold_path, pred_path, db_ids=[x["db_id"] for x in valid_records]
        )

        results["spider_eval"] = {
            "gold_file": gold_path,
            "pred_file": pred_path,
            "record_count": len(valid_records),
            **eval_result,
        }

        if eval_result.get("ok"):

            metrics = eval_result.get("metrics", {})

            if eval_result.get("db_dir"):

                log_progress(f"[Spider Eval] DB dir: {eval_result['db_dir']}")

            log_progress(f"[Spider Eval] Success. Parsed metrics: {metrics}")

        else:

            log_progress(
                f"[Spider Eval] Failed: {eval_result.get('error', 'unknown error')}"
            )

            if eval_result.get("db_dir"):

                log_progress(f"[Spider Eval] DB dir: {eval_result['db_dir']}")

            if eval_result.get("missing_db_ids_preview"):

                log_progress(
                    f"[Spider Eval] Missing db_id preview: {eval_result['missing_db_ids_preview']}"
                )

            if eval_result.get("db_candidates"):

                log_progress(
                    f"[Spider Eval] DB candidates: {eval_result['db_candidates']}"
                )

            if eval_result.get("stderr"):

                log_progress(f"[Spider Eval] stderr:\n{eval_result['stderr']}")

    if method == "Our-System" and save_index_snapshot_path:

        save_path = os.path.abspath(save_index_snapshot_path)

        try:

            learner.index.save_to_disk(save_path)

            results["saved_index_snapshot_path"] = save_path

            log_progress(f"[Snapshot] Saved index snapshot to: {save_path}")

        except Exception as e:

            log_progress(f"[Snapshot] Failed to save index snapshot: {e}")

    return results


def main():

    log_progress("=== Starting Comprehensive Performance Experiment ===")

    log_progress(f"=== Starting Experiment: {CURRENT_DATASET} ===")

    log_progress(f"Logs will be saved to: {log_path}")

    log_progress(f"Init Size: {INIT_INDEX_SIZE}")

    log_progress(f"Experiment Mode: {EXPERIMENT_MODE}")

    if EXPERIMENT_MODE == "throughput":

        log_progress(
            "Throughput Config: "
            f"Concurrency={THROUGHPUT_CONCURRENCY_LEVELS}, "
            f"Duration={THROUGHPUT_DURATION_SEC}s, Warmup={THROUGHPUT_WARMUP_SEC}s, "
            f"SamplePool={THROUGHPUT_SAMPLE_SIZE}"
        )

    log_progress("Loading Base Model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True
    ).to(device)

    model.eval()

    all_results = []

    use_policy_warmup_snapshot_eval = (
        EXPERIMENT_MODE == "e2e"
        and ENABLE_SHARED_WARMUP_POLICY_EVAL
        and "Our-System" in METHODS
    )

    if use_policy_warmup_snapshot_eval:

        log_progress(
            "[Workflow] Per-policy warmup snapshot + policy daytime eval is enabled."
        )

        log_progress(
            f"[Workflow] Warmup days={SHARED_WARMUP_DAYS}, policy eval days={POLICY_EVAL_DAYS}"
        )

    for method in METHODS:

        if use_policy_warmup_snapshot_eval and method == "Our-System":

            policy_list = EVICTION_POLICIES

        else:

            policy_list = EVICTION_POLICIES if method == "Our-System" else [None]

        for policy in policy_list:

            policy_name = policy.name if policy is not None else "N/A"

            try:

                torch.cuda.empty_cache()

                model = model.to(device)

                model.eval()

                if use_policy_warmup_snapshot_eval and method == "Our-System":

                    policy_warmup_snapshot_path = build_policy_warmup_snapshot_path(
                        CURRENT_DATASET,
                        SHARED_WARMUP_DAYS,
                        policy,
                    )

                    log_progress(
                        f"[Workflow] Policy={policy_name} warmup snapshot: {policy_warmup_snapshot_path}"
                    )

                    if REUSE_SHARED_WARMUP_SNAPSHOT_IF_EXISTS and os.path.exists(
                        policy_warmup_snapshot_path
                    ):

                        log_progress(
                            f"[Workflow] Reusing warmup snapshot for policy={policy_name}."
                        )

                    else:

                        log_progress(
                            f"[Workflow] Running warmup (no eviction) for policy={policy_name}..."
                        )

                        _ = run_simulation(
                            CURRENT_DATASET,
                            method,
                            model,
                            tokenizer,
                            device,
                            eviction_policy=policy,
                            run_days=SHARED_WARMUP_DAYS,
                            enable_daily_slow_learning=True,
                            disable_eviction=True,
                            pre_evict_count=0,
                            preload_index_path=None,
                            save_index_snapshot_path=policy_warmup_snapshot_path,
                            experiment_stage=f"policy_warmup_no_eviction_{policy.name.lower()}",
                        )

                    res = run_simulation(
                        CURRENT_DATASET,
                        method,
                        model,
                        tokenizer,
                        device,
                        eviction_policy=policy,
                        run_days=POLICY_EVAL_DAYS,
                        enable_daily_slow_learning=False,
                        disable_eviction=False,
                        pre_evict_count=EVICTION_BUFFER,
                        preload_index_path=policy_warmup_snapshot_path,
                        save_index_snapshot_path=None,
                        experiment_stage=f"policy_daytime_eval_from_policy_warmup_{policy.name.lower()}",
                    )

                else:

                    res = run_simulation(
                        CURRENT_DATASET,
                        method,
                        model,
                        tokenizer,
                        device,
                        eviction_policy=policy,
                    )

                all_results.append(res)

            except Exception as e:

                log_progress(
                    f"[Error] Experiment failed for {CURRENT_DATASET}-{method}-{policy_name}: {e}"
                )

                import traceback

                traceback.print_exc()

    log_progress(f"Saving results to {RESULT_FILE}...")

    with open(RESULT_FILE, "w", encoding="utf-8") as f:

        json.dump(all_results, f, indent=2)

    log_progress("Experiment Completed.")


if __name__ == "__main__":

    main()
