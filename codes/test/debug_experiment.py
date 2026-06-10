import os

import sys

import time

import json

import re

import subprocess

import torch

import random

import numpy as np

from datetime import datetime

current_dir = os.path.dirname(os.path.abspath(__file__))

core_dir = os.path.abspath(os.path.join(current_dir, "../core"))

sys.path.append(core_dir)

from index import ExemplarCache, OnlineClusterIndex

from router import QueryRouter

from assembler import QueryAssembler

from learner import FastLearner

from sql_prompt_generator import SQLPromptGenerator

from transformers import AutoTokenizer, AutoModelForCausalLM

CURRENT_DATASET = "gooaq"

DATASET_CONFIGS = {
    "popqa_hotspot": {
        "path": os.path.join(current_dir, "../../data/popqa/popqa_hotspot.jsonl"),
        "type": "jsonl_single",
        "cache_file": "popqa_hotspot_deepseek_benchmark.jsonl",
        "q_key": "question",
        "a_key": "answers",
    },
    "streamingqa": {
        "path": os.path.join(current_dir, "../../data/streamingqa/train.jsonl"),
        "type": "jsonl_single_no_shuffle",
        "split_idx": 90000,
        "cache_file": "streamingqa_deepseek_benchmark.jsonl",
        "q_key": "question",
        "a_key": "answers",
    },
    "MS": {
        "train_path": os.path.join(current_dir, "../../data/MS/train_v2.1.jsonl"),
        "dev_path": os.path.join(current_dir, "../../data/MS/dev_v2.1.jsonl"),
        "type": "jsonl_split",
        "cache_file": "MS_deepseek_benchmark.jsonl",
        "q_key": "query",
        "a_key": "answers",
    },
    "eli5": {
        "train_path": os.path.join(current_dir, "../../data/eli5/train.jsonl"),
        "dev_path": os.path.join(current_dir, "../../data/eli5/test.jsonl"),
        "type": "jsonl_split",
        "cache_file": "eli5_deepseek_benchmark.jsonl",
        "q_key": "title",
        "a_key": "answers",
    },
    "gsm8k": {
        "train_path": os.path.join(current_dir, "../../data/gsm8k/train.jsonl"),
        "dev_path": os.path.join(current_dir, "../../data/gsm8k/test.jsonl"),
        "type": "jsonl_split",
        "cache_file": "gsm8k_deepseek_benchmark.jsonl",
        "q_key": "question",
        "a_key": "answer",
    },
    "spider": {
        "train_path": os.path.join(current_dir, "../../data/spider/train_spider.json"),
        "dev_path": os.path.join(current_dir, "../../data/spider/dev.json"),
        "tables_path": os.path.join(current_dir, "../../data/spider/tables.json"),
        "type": "spider",
        "cache_file": "spider_deepseek_benchmark.jsonl",
        "q_key": "question",
        "a_key": "query",
    },
    "gooaq": {
        "path": os.path.join(current_dir, "../../data/gooaq/gooaq.jsonl"),
        "split": os.path.join(current_dir, "../../data/gooaq/split.json"),
        "type": "jsonl_gooaq",
        "cache_file": "gooaq_deepseek_benchmark.jsonl",
        "q_key": "question",
        "a_key": "short_answer",
    },
}

CFG = DATASET_CONFIGS[CURRENT_DATASET]

MODEL_PATH = os.path.join(current_dir, "../../models/Qwen2.5-7B-Instruct")

CACHE_DIR = os.path.join(current_dir, "../../data/cloud_cache")

TEST_DAYS = 1

SAMPLES_PER_DAY = 10

INIT_INDEX_SIZE = 3200000

GOOAQ_INIT_INDEX_SIZE = 3200000

DAILY_SLOW_LEARN_MAX_SAMPLES = 0

similarity_threshold = 0.97

LOG_FILE = os.path.join(
    current_dir,
    f"../../log/debug_{CURRENT_DATASET}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
)

SQL_EVAL_DIR = os.path.join(current_dir, "test-suite-sql-eval-master")

SQL_EVAL_DATABASE_DIR = os.path.join(SQL_EVAL_DIR, "database")

SPIDER_EVAL_ENABLED = True

SPIDER_EVAL_TYPE = "all"

SPIDER_EVAL_PLUG_VALUE = True

SPIDER_EVAL_KEEP_DISTINCT = False

SPIDER_EVAL_PROGRESS_BAR = False


class MockCloudClient:

    def __init__(self, dataset_name):

        self.cache_map = {}

        cache_filename = DATASET_CONFIGS[dataset_name]["cache_file"]

        path = os.path.join(CACHE_DIR, cache_filename)

        if os.path.exists(path):

            print(f"[Mock] Loading cache from {path}...")

            with open(path, "r", encoding="utf-8") as f:

                for line in f:

                    try:

                        rec = json.loads(line)

                        self.cache_map[rec["question"]] = rec

                    except:

                        pass

        else:

            print(f"[Mock] Warning: Cache file not found: {path}")

        print(f"[Mock] Loaded {len(self.cache_map)} records for {dataset_name}.")

    def generate(self, query: str, system_prompt: str = None) -> str:

        if query in self.cache_map:

            return self.cache_map[query]["cloud_pred"]

        return f"[Mock Error] Cache Miss for: {query[:20]}..."


def load_jsonl_data(path, q_key, a_key, dataset_name, limit=None):

    data = []

    if not os.path.exists(path):

        return []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            try:

                obj = json.loads(line)

                q = obj.get(q_key)

                ans = obj.get(a_key)

                if dataset_name == "MS":

                    if not ans or "No Answer Present." in ans:

                        continue

                if q and ans:

                    data.append(
                        {
                            "question": q,
                            "answers": ans if isinstance(ans, list) else [ans],
                        }
                    )

            except:

                continue

            if limit and len(data) >= limit:

                break

    return data


def load_eli5_data(path, limit=None):

    data = []

    if not os.path.exists(path):

        print(f"[Error] Path not found: {path}")

        return []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            try:

                obj = json.loads(line)

                question = obj.get("title", "")

                ans_obj = obj.get("answers", {})

                ans_texts = ans_obj.get("text", [])

                ans_scores = ans_obj.get("score", [])

                if question and ans_texts:

                    best_idx = 0

                    if len(ans_scores) > 0:

                        best_idx = ans_scores.index(max(ans_scores))

                    data.append(
                        {
                            "question": question,
                            "answers": ans_texts,
                            "canonical_answer": ans_texts[best_idx],
                        }
                    )

            except Exception as e:

                continue

            if limit and len(data) >= limit:

                break

    return data


def load_spider_data(path, limit=None):

    data = []

    if not os.path.exists(path):

        print(f"[Error] Path not found: {path}")

        return data

    records = []

    with open(path, "r", encoding="utf-8") as f:

        raw = f.read().strip()

    if not raw:

        return data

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

                records.append(json.loads(line))

            except Exception:

                continue

    for obj in records:

        q = obj.get("question")

        sql = obj.get("query")

        db_id = obj.get("db_id", "")

        if q and sql and db_id:

            data.append(
                {
                    "question": q,
                    "answers": [sql],
                    "canonical_answer": sql,
                    "query_meta": {"db_id": str(db_id)},
                }
            )

            if limit and len(data) >= limit:

                break

    return data


def load_gooaq_data(path, split_path, split_type="train", limit=None):

    data = []

    if not os.path.exists(path) or not os.path.exists(split_path):

        print(f"[Error] GooAQ Path not found: {path} or {split_path}")

        return data

    with open(split_path, "r", encoding="utf-8") as f:

        splits = json.load(f)

    target_ids = set()

    for item in splits.get(split_type, []):

        if isinstance(item, list):

            target_ids.add(item[0])

        else:

            target_ids.add(item)

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            try:

                obj = json.loads(line)

                if obj.get("id") not in target_ids:

                    continue

                q = obj.get("question")

                ans = obj.get("short_answer")

                if q and ans:

                    data.append(
                        {"question": q, "answers": [ans], "canonical_answer": ans}
                    )

                    if limit and len(data) >= limit:

                        break

            except Exception:

                continue

    return data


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


def normalize_sql_prediction(prediction):

    if not prediction:

        return ""

    text = str(prediction).strip()

    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)

    if fence:

        text = fence.group(1).strip()

    sql_start = re.search(r"\b(select|with)\b", text, flags=re.IGNORECASE)

    if sql_start:

        text = text[sql_start.start() :].strip()

    if ";" in text:

        text = text.split(";", 1)[0].strip() + ";"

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
        os.path.join(current_dir, "../../data/spider/database"),
        os.path.join(current_dir, "../../data/spider/databases"),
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


def run_spider_sql_evaluation(gold_path, pred_path, table_file, db_ids):

    eval_py = os.path.abspath(os.path.join(SQL_EVAL_DIR, "evaluation.py"))

    gold_path = os.path.abspath(gold_path)

    pred_path = os.path.abspath(pred_path)

    table_file = os.path.abspath(table_file) if table_file else table_file

    db_dir = resolve_spider_database_dir(db_ids)

    if not os.path.exists(eval_py):

        return {"ok": False, "error": f"evaluation.py not found: {eval_py}"}

    if not db_dir or not os.path.exists(db_dir):

        return {
            "ok": False,
            "error": "no valid spider database dir found",
            "db_candidates": [
                os.path.abspath(SQL_EVAL_DATABASE_DIR),
                os.path.abspath(
                    os.path.join(current_dir, "../../data/spider/database")
                ),
                os.path.abspath(
                    os.path.join(current_dir, "../../data/spider/databases")
                ),
            ],
        }

    missing_db_ids = find_missing_spider_sqlite(db_dir, db_ids)

    if missing_db_ids:

        return {
            "ok": False,
            "error": f"missing sqlite files for {len(missing_db_ids)} db_id(s)",
            "db_dir": db_dir,
            "missing_db_ids_preview": missing_db_ids[:20],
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


def main():

    f_log = open(LOG_FILE, "w", encoding="utf-8")

    def log(msg):

        print(msg)

        f_log.write(msg + "\n")

        f_log.flush()

    log("=== DEEP DEBUG EXPERIMENT START ===")

    log("Loading Model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True
    ).to(device)

    model.eval()

    log(f"Configuring data for dataset: {CURRENT_DATASET}")

    index_data = []

    test_stream = []

    if CURRENT_DATASET == "eli5":

        index_data = load_eli5_data(CFG["train_path"], limit=INIT_INDEX_SIZE)

        test_stream = load_eli5_data(CFG["dev_path"])

        random.seed(42)

        random.shuffle(test_stream)

    elif CURRENT_DATASET == "spider":

        index_data = load_spider_data(CFG["train_path"], limit=INIT_INDEX_SIZE)

        test_stream = load_spider_data(CFG["dev_path"])

        random.seed(42)

        random.shuffle(test_stream)

    elif CURRENT_DATASET == "gooaq":

        actual_init_index_size = GOOAQ_INIT_INDEX_SIZE

        index_data = load_gooaq_data(
            CFG["path"], CFG["split"], split_type="train", limit=actual_init_index_size
        )

        test_stream = load_gooaq_data(CFG["path"], CFG["split"], split_type="dev")

        random.seed(42)

        random.shuffle(test_stream)

    else:

        if CFG["type"] == "jsonl_single":

            all_data = load_jsonl_data(
                CFG["path"], CFG["q_key"], CFG["a_key"], CURRENT_DATASET
            )

            random.seed(42)

            random.shuffle(all_data)

            index_data = all_data[:INIT_INDEX_SIZE]

            test_stream = all_data[INIT_INDEX_SIZE:]

        elif CFG["type"] == "jsonl_single_no_shuffle":

            all_data = load_jsonl_data(
                CFG["path"], CFG["q_key"], CFG["a_key"], CURRENT_DATASET
            )

            boundary = CFG.get("split_idx", 90000)

            index_data = all_data[:INIT_INDEX_SIZE]

            test_stream = all_data[boundary:]

        elif CFG["type"] == "jsonl_split":

            index_data = load_jsonl_data(
                CFG["train_path"],
                CFG["q_key"],
                CFG["a_key"],
                CURRENT_DATASET,
                limit=INIT_INDEX_SIZE,
            )

            test_stream = load_jsonl_data(
                CFG["dev_path"], CFG["q_key"], CFG["a_key"], CURRENT_DATASET
            )

            random.seed(42)

            random.shuffle(test_stream)

    log(
        f"Total Loaded for {CURRENT_DATASET}. Index Data: {len(index_data)}. Test Stream: {len(test_stream)}"
    )

    INDEX_SAVE_DIR = os.path.join(current_dir, "../../saved_indices")

    os.makedirs(INDEX_SAVE_DIR, exist_ok=True)

    actual_init_index_size = (
        GOOAQ_INIT_INDEX_SIZE if CURRENT_DATASET == "gooaq" else INIT_INDEX_SIZE
    )

    index_filename = f"{similarity_threshold}index_{CURRENT_DATASET}_{actual_init_index_size}_kbci.pkl"

    index_path = os.path.join(INDEX_SAVE_DIR, index_filename)

    debug_capacity = actual_init_index_size + TEST_DAYS * SAMPLES_PER_DAY + 100

    index = None

    cache = None

    if os.path.exists(index_path):

        log(f"Found saved index at {index_path}. Loading...")

        original_stdout = sys.stdout

        sys.stdout = open(os.devnull, "w")

        try:

            index = OnlineClusterIndex.load_from_disk(
                index_path,
                similarity_threshold=similarity_threshold,
                max_capacity=debug_capacity,
                kbci=True,
                stopword_ratio_threshold=0.00004,
            )

        except Exception:

            index = None

        sys.stdout = original_stdout

        if index:

            cache = index.cache

            log(
                f"[Success] Loaded Index. Size: {index.total_exemplars}, Clusters: {len(index.clusters)}"
            )

    if index is None:

        log(f"Building new index with {len(index_data)} samples...")

        cache = ExemplarCache()

        index = OnlineClusterIndex(
            cache,
            similarity_threshold=similarity_threshold,
            max_capacity=debug_capacity,
            kbci=True,
        )

        idx_tuples = []

        for d in index_data:

            ans = d.get("canonical_answer") or (d["answers"][0] if d["answers"] else "")

            idx_tuples.append((d["question"], ans))

        sys.stdout = open(os.devnull, "w")

        index.build_from_dataset_fast(idx_tuples, model, tokenizer, device)

        sys.stdout = sys.__stdout__

        log(f"Index Built. Size: {index.total_exemplars}")

        index.save_to_disk(index_path)

        log(f"Index saved to {index_path}")

    bridge_size = len(index.keyword_bridge)

    total_tokens = index.total_tokens_seen

    print(f"[KBCI Stats] Total Tokens Seen: {total_tokens}, Bridge Keys: {bridge_size}")

    if bridge_size == 0 and total_tokens > 0:

        print(
            "[Warning] Bridge is empty! Threshold might be too strict or data too small."
        )

    log("Initializing System Components...")

    router = QueryRouter(index, max_k=19)

    log(
        f"[Init Router] Slope: {router.sparsity_slope}, Intercept: {router.sparsity_intercept}"
    )

    log(
        f"[Init Router] Logic: If I=0 -> K={int(router.sparsity_intercept)}; If I=1 -> K={int(router.sparsity_slope + router.sparsity_intercept)}"
    )

    sql_prompt_generator = None

    if CURRENT_DATASET == "spider":

        tables_path = CFG.get("tables_path", "")

        if tables_path:

            sql_prompt_generator = SQLPromptGenerator(tables_path)

    assembler = QueryAssembler(sql_prompt_generator=sql_prompt_generator)

    learner = FastLearner(model, tokenizer, index, router, assembler)

    learner.cloud_client = MockCloudClient(CURRENT_DATASET)

    learner.cloud_use_icl = False

    spider_eval_records = []

    curr_ptr = 0

    original_slope = router.sparsity_slope

    original_intercept = router.sparsity_intercept

    for day in range(1, TEST_DAYS + 1):

        log(f"\n\n{'='*40} DAY {day} {'='*40}")

        day_batch = test_stream[curr_ptr : curr_ptr + SAMPLES_PER_DAY]

        curr_ptr += SAMPLES_PER_DAY

        if not day_batch:

            break

        log(f">>> [Day {day}] Inference Phase")

        for i, item in enumerate(day_batch):

            q = item["question"]

            gt_list = item["answers"]

            query_meta = item.get("query_meta", {})

            q_type = (
                " [Source]"
                if item.get("is_hotspot_source")
                else (" [Variant]" if item.get("is_variant") else " [Normal]")
            )

            src_id = item.get("variant_source_id", "N/A")

            log(f"------------------------------------------------------------")

            log(f"Query #{i+1}{q_type}: {q}")

            res = learner.predict_pipeline(
                q, ground_truth=gt_list[0] if gt_list else "", query_meta=query_meta
            )

            metrics = res["metrics"]

            decision = res["route_decision"]

            dynamic_k = res.get("dynamic_k", "?")

            i_query = metrics.get("I_query", -1)

            ppl = res.get("ppl", -1)

            log(f"  [Router Trace]")

            log(
                f"    Calculated I_query : {i_query:.4f} (Avg of best semantic match in Dual-Path)"
            )

            log(f"    Dynamic K          : {dynamic_k} (Based on current curve)")

            log(f"    Decision           : {decision}")

            log(f"    Clusters Found     : {metrics.get('clusters_found', 0)}")

            expected_k = int(
                router.sparsity_slope * i_query + router.sparsity_intercept
            )

            expected_k = max(0, min(expected_k, router.max_k))

            if dynamic_k != expected_k:

                log(f"    [WARNING] K Mismatch! Expected {expected_k}, got {dynamic_k}")

            exemplar_ids = res["exemplar_ids"]

            if exemplar_ids:

                log(f"  [Retriever] Found {len(exemplar_ids)} exemplars:")

                for rank, eid in enumerate(exemplar_ids):

                    ex_obj = index.get_exemplar(eid)

                    if ex_obj:

                        content = cache.get(eid).replace("\n", " ")

                        q_part = content.split("Answer:")[0].replace("\n", " ").strip()

                        q_tokens = index._tokenize_and_filter(q)

                        ex_tokens = ex_obj.keywords

                        overlap = q_tokens.intersection(ex_tokens)

                        log(
                            f"    #{rank+1} ID:{eid[:6]} | I={ex_obj.internalization_score:.4f} | Dist={ex_obj.cluster_distance:.4f} | '{q_part}'"
                        )

            else:

                log(f"  [Retriever] No exemplars retrieved.")

            pred = res["answer"]

            if CURRENT_DATASET == "spider":

                db_id = str(query_meta.get("db_id", "")).strip()

                gold_sql = str(gt_list[0]).strip() if gt_list else ""

                pred_sql = normalize_sql_prediction(pred)

                spider_eval_records.append(
                    {"db_id": db_id, "gold_sql": gold_sql, "pred_sql": pred_sql}
                )

                is_correct = False

            else:

                is_correct = llm_judge(model, tokenizer, device, q, gt_list, pred)

            log(f"  [Result] Pred: {pred}")

            log(f"           Judge: {'✅ Correct' if is_correct else '❌ Wrong'}")

            pass

        log(f"\n>>> [Day {day}] Slow Learning Phase (Training & Parameter Update)")

        pre_train_i = {}

        buffer_ids = set()

        for exp in learner.slow_learner.daily_buffer:

            for eid in exp["exemplar_ids"]:

                buffer_ids.add(eid)

        for eid in buffer_ids:

            ex = index.get_exemplar(eid)

            if ex:

                pre_train_i[eid] = ex.internalization_score

        log(f"Starting optimize_pipeline...")

        sys.stdout = open(os.devnull, "w")

        results = learner.slow_learner.optimize_pipeline(
            epochs=2, learning_rate=1e-4, max_train_samples=DAILY_SLOW_LEARN_MAX_SAMPLES
        )

        sys.stdout = sys.__stdout__

        train_report = results.get("train_report", [])

        log(f"\n  [Slow Learning: Per-Sample Internalization Trace]")

        if not train_report:

            log("    No training samples processed (Buffer empty).")

        else:

            for idx, entry in enumerate(train_report):

                q_text = entry["query"]

                log(f"  Sample #{idx+1} | Query: {q_text[:60]}...")

                kept_contexts = entry.get("kept_contexts", [])

                if not kept_contexts:

                    log("    -> [Masked] All contexts were masked for this sample.")

                else:

                    for ctx in kept_contexts:

                        eid = ctx["id"]

                        old_i = ctx["old_i"]

                        new_i = ctx["new_i"]

                        delta = new_i - old_i

                        raw_content = cache.get(eid)

                        ctx_preview = (
                            raw_content.replace("\n", " ")[:50]
                            if raw_content
                            else "N/A"
                        )

                        log(
                            f"    - Exem: {eid[:6]} | I: {old_i:.4f} -> {new_i:.4f} ({delta:+.4f}) | {ctx_preview}..."
                        )

        sparsity_report = results.get("sparsity_report", [])

        params = results.get("params", (None, None))

        log("  [Sparsity Analysis Debug]")

        if not sparsity_report:

            log("    No data for sparsity analysis.")

        else:

            log(f"    Analyzed {len(sparsity_report)} samples.")

            log(
                f"    {'Query (Truncated)':<30} | {'I (Internalization)':<18} | {'Data Source':<15} | {'Optimal K':<5}"
            )

            log("-" * 80)

            exact_source_count = 0

            for entry in sparsity_report:

                q_disp = entry["query"]

                i_val = entry["internalization"]

                source = entry.get("source", "Unknown")

                opt_k = entry["optimal_k"]

                log(
                    f"    {q_disp:<30} | {i_val:.4f}             | {source:<15} | {opt_k:<5}"
                )

                if "Exact" in source:

                    exact_source_count += 1

            log("-" * 80)

            log(
                f"    Total 'Index(Exact)' hits: {exact_source_count}/{len(sparsity_report)}"
            )

            if exact_source_count == 0:

                log(
                    "    [WARNING] No Exact I values found! Check if 'self_id' is being saved correctly in FastLearner."
                )

        if params[0] is not None:

            slope, intercept = params

            log(f"  [Curve Fitting Result]")

            log(
                f"    Old Params: Slope={original_slope:.2f}, Intercept={original_intercept:.2f}"
            )

            log(f"    New Params: Slope={slope:.2f}, Intercept={intercept:.2f}")

            if slope > 0:

                log(
                    "    [Anomaly] Slope is POSITIVE! This means higher internalization leads to MORE context. Check logic."
                )

            else:

                log("    [Check] Slope is Negative (OK).")

        else:

            log("  [Curve Fitting] Failed (Not enough data points).")

    if CURRENT_DATASET == "spider" and SPIDER_EVAL_ENABLED:

        log("\n>>> Running Spider Official Test-Suite Evaluation")

        eval_dir = os.path.abspath(os.path.join(current_dir, "../../log/spider_eval"))

        os.makedirs(eval_dir, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        gold_path = os.path.join(eval_dir, f"debug_{stamp}_gold.txt")

        pred_path = os.path.join(eval_dir, f"debug_{stamp}_pred.txt")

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

        log(f"[Spider Eval] Gold saved to: {gold_path}")

        log(f"[Spider Eval] Pred saved to: {pred_path}")

        eval_result = run_spider_sql_evaluation(
            gold_path=gold_path,
            pred_path=pred_path,
            table_file=CFG.get("tables_path"),
            db_ids=[x["db_id"] for x in valid_records],
        )

        if eval_result.get("ok"):

            log(f"[Spider Eval] DB dir: {eval_result.get('db_dir')}")

            log(f"[Spider Eval] Metrics: {eval_result.get('metrics', {})}")

        else:

            log(f"[Spider Eval] Failed: {eval_result.get('error', 'unknown error')}")

            if eval_result.get("db_dir"):

                log(f"[Spider Eval] DB dir: {eval_result['db_dir']}")

            if eval_result.get("missing_db_ids_preview"):

                log(
                    f"[Spider Eval] Missing db_id preview: {eval_result['missing_db_ids_preview']}"
                )

            if eval_result.get("db_candidates"):

                log(f"[Spider Eval] DB candidates: {eval_result['db_candidates']}")

            if eval_result.get("stderr"):

                log(f"[Spider Eval] stderr:\n{eval_result['stderr']}")

    f_log.close()

    print(f"\nDebug finished. Logs: {LOG_FILE}")


if __name__ == "__main__":

    main()
