import os

import sys

import time

import json

import torch

import csv

import ast

import random

from tqdm import tqdm

import traceback

current_dir = os.path.dirname(os.path.abspath(__file__))

core_dir = os.path.abspath(os.path.join(current_dir, "../core"))

sys.path.append(core_dir)

from cloud_client import DeepSeekClient

from gemini_client import GeminiClient

from sql_prompt_generator import SQLPromptGenerator

from assembler import QueryAssembler

from transformers import AutoTokenizer, AutoModelForCausalLM

CURRENT_DATASET = "gooaq"

CLOUD_PROVIDER = "deepseek"

DATA_ROOT = os.path.join(current_dir, "../../data")

MODEL_PATH = os.path.join(current_dir, "../../models/Qwen2.5-7B-Instruct")

CACHE_DIR = os.path.join(DATA_ROOT, "cloud_cache")

os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_FILE = os.path.join(
    CACHE_DIR, f"{CURRENT_DATASET}_{CLOUD_PROVIDER}_benchmark.jsonl"
)

DATASET_CONFIG = {
    "popqa": {
        "path": os.path.join(DATA_ROOT, "popqa", "test.tsv"),
        "type": "tsv_single",
        "idx_split_size": 11267,
    },
    "popqa_hotspot": {
        "path": os.path.join(DATA_ROOT, "popqa", "popqa_hotspot.jsonl"),
        "type": "jsonl_single",
        "idx_split_size": 70000,
        "test_limit": 10765,
    },
    "popqa_hotspot_test": {
        "path": os.path.join(DATA_ROOT, "popqa", "popqa_hotspot_test.jsonl"),
        "type": "jsonl",
        "test_limit": 7000,
    },
    "NQ": {
        "path": os.path.join(DATA_ROOT, "NQ", "NQ-open.dev.jsonl"),
        "type": "jsonl",
        "test_limit": 3000,
    },
    "MS": {
        "path": os.path.join(DATA_ROOT, "MS", "dev_v2.1.jsonl"),
        "type": "jsonl",
        "test_limit": 3000,
    },
    "streamingqa": {
        "path": os.path.join(DATA_ROOT, "streamingqa", "eval.jsonl"),
        "type": "jsonl",
        "test_limit": 3000,
    },
    "eli5": {
        "path": os.path.join(DATA_ROOT, "eli5", "test.jsonl"),
        "type": "jsonl_eli5",
        "test_limit": 700,
    },
    "gsm8k": {
        "path": os.path.join(DATA_ROOT, "gsm8k", "test.jsonl"),
        "type": "jsonl",
        "test_limit": 700,
    },
    "spider": {
        "path": os.path.join(DATA_ROOT, "spider", "dev.json"),
        "tables": os.path.join(DATA_ROOT, "spider", "tables.json"),
        "type": "spider",
        "test_limit": 700,
    },
    "gooaq": {
        "path": os.path.join(DATA_ROOT, "gooaq", "gooaq.jsonl"),
        "split": os.path.join(DATA_ROOT, "gooaq", "split.json"),
        "type": "jsonl_gooaq",
        "test_limit": 1000,
    },
}

STRICT_PROVIDER_USAGE = False


def build_cache_key(dataset_name, question, query_meta=None):

    if dataset_name == "spider":

        db_id = ""

        if isinstance(query_meta, dict):

            db_id = str(query_meta.get("db_id", "")).strip()

        return f"{question}||{db_id}"

    return question


def load_data(dataset_name):

    cfg = DATASET_CONFIG[dataset_name]

    path = cfg["path"]

    raw_data = []

    print(f"Loading {dataset_name} from {path}...")

    if not os.path.exists(path):

        print(f"Error: Path not found {path}")

        return []

    if cfg["type"] == "tsv_single":

        with open(path, "r", encoding="utf-8") as f:

            reader = csv.reader(f, delimiter="\t")

            header = next(reader)

            try:

                q_idx = header.index("question")

                a_idx = header.index("possible_answers")

            except ValueError:

                q_idx = 15

                a_idx = 16

            rows = list(reader)

            for row in rows:

                if len(row) > max(q_idx, a_idx):

                    q = row[q_idx]

                    ans_str = row[a_idx]

                    try:

                        ans_list = ast.literal_eval(ans_str)

                        if not isinstance(ans_list, list):

                            ans_list = [str(ans_list)]

                    except:

                        ans_list = [ans_str]

                    raw_data.append((q, ans_list))

    elif cfg["type"] == "jsonl" or cfg["type"] == "jsonl_single":

        with open(path, "r", encoding="utf-8") as f:

            for line in f:

                try:

                    obj = json.loads(line)

                    if dataset_name == "MS":

                        q = obj.get("query", "")

                        ans = obj.get("answers", [])

                        if not ans or "No Answer Present." in ans:

                            continue

                    else:

                        q = obj.get("question", "")

                        ans = obj.get("answers", [])

                        if not ans:

                            ans = obj.get("answer", [])

                            if ans and not isinstance(ans, list):

                                ans = [ans]

                    if q and ans:

                        raw_data.append((q, ans))

                except:

                    continue

    elif cfg["type"] == "jsonl_eli5":

        with open(path, "r", encoding="utf-8") as f:

            for line in f:

                try:

                    obj = json.loads(line)

                    q = obj.get("title", "")

                    ans_obj = obj.get("answers", {})

                    ans_list = ans_obj.get("text", [])

                    if q and ans_list:

                        raw_data.append((q, ans_list))

                except:

                    continue

    elif cfg["type"] == "jsonl_gooaq":

        with open(cfg["split"], "r", encoding="utf-8") as f:

            splits = json.load(f)

        target_ids = set()

        for item in splits.get("test", []):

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

                        raw_data.append((q, [ans]))

                except:

                    continue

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

                        records.append(json.loads(line))

                    except Exception:

                        continue

        for obj in records:

            q = obj.get("question", "")

            sql = obj.get("query", "")

            db_id = str(obj.get("db_id", "")).strip()

            if q and sql and db_id:

                raw_data.append((q, [sql], {"db_id": db_id}))

    print(f"Raw data loaded: {len(raw_data)} samples.")

    random.seed(42)

    random.shuffle(raw_data)

    print("Data shuffled with seed 42.")

    final_test_data = []

    if cfg["type"] == "tsv_single" or cfg["type"] == "jsonl_single":

        split_idx = cfg.get("idx_split_size", 0)

        final_test_data = raw_data[split_idx:]

        print(f"Applying Split: Skipped first {split_idx} samples (used for Index).")

    else:

        final_test_data = raw_data

        print("Using full dev set for testing.")

    limit = cfg.get("test_limit", None)

    if limit is not None and limit > 0:

        if len(final_test_data) > limit:

            final_test_data = final_test_data[:limit]

            print(
                f"⚠️ Limit Applied: Truncated to {limit} samples for cache generation."
            )

        else:

            print(
                f"Limit ({limit}) is larger than available data ({len(final_test_data)}), utilizing all."
            )

    print(f"Final Test Set Size: {len(final_test_data)}")

    return final_test_data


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


def _safe_int(x):

    try:

        return int(x)

    except:

        return None


def _extract_text_from_response(resp):

    if resp is None:

        return ""

    if isinstance(resp, str):

        return resp.strip()

    if isinstance(resp, tuple):

        return str(resp[0]).strip() if len(resp) > 0 else ""

    if isinstance(resp, dict):

        for k in ("text", "answer", "content", "response", "output", "cloud_pred"):

            v = resp.get(k)

            if v is not None:

                return str(v).strip()

        try:

            return str(resp["choices"][0]["message"]["content"]).strip()

        except:

            return str(resp).strip()

    for attr in ("text", "answer", "content", "response", "output"):

        v = getattr(resp, attr, None)

        if v is not None:

            return str(v).strip()

    try:

        return str(resp.choices[0].message.content).strip()

    except:

        return str(resp).strip()


def _extract_usage_from_obj(obj):

    if obj is None:

        return None, None

    if isinstance(obj, dict):

        usage = obj.get("usage", obj)

        in_tok = _safe_int(
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("promptTokenCount")
            or usage.get("inputTokenCount")
            or usage.get("prompt_eval_count")
        )

        out_tok = _safe_int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("candidatesTokenCount")
            or usage.get("outputTokenCount")
            or usage.get("eval_count")
        )

        return in_tok, out_tok

    usage = getattr(obj, "usage", None)

    if usage is not None:

        in_tok = _safe_int(
            getattr(usage, "prompt_tokens", None)
            or getattr(usage, "input_tokens", None)
            or getattr(usage, "promptTokenCount", None)
            or getattr(usage, "inputTokenCount", None)
            or getattr(usage, "prompt_eval_count", None)
        )

        out_tok = _safe_int(
            getattr(usage, "completion_tokens", None)
            or getattr(usage, "output_tokens", None)
            or getattr(usage, "candidatesTokenCount", None)
            or getattr(usage, "outputTokenCount", None)
            or getattr(usage, "eval_count", None)
        )

        return in_tok, out_tok

    return None, None


def _extract_usage_from_json_text(resp_text):

    if not isinstance(resp_text, str):

        return None, None

    s = resp_text.strip()

    if not (s.startswith("{") and s.endswith("}")):

        return None, None

    try:

        obj = json.loads(s)

    except:

        return None, None

    return _extract_usage_from_obj(obj)


def _probe_client_side_usage(client):

    for attr in ("last_usage", "_last_usage", "usage", "_usage"):

        if hasattr(client, attr):

            i, o = _extract_usage_from_obj(getattr(client, attr, None))

            if i is not None and o is not None:

                return i, o, "provider_usage_from_client_state"

    for fn_name in ("get_last_usage", "get_usage", "get_token_usage"):

        fn = getattr(client, fn_name, None)

        if callable(fn):

            try:

                i, o = _extract_usage_from_obj(fn())

                if i is not None and o is not None:

                    return i, o, "provider_usage_from_client_state"

            except:

                pass

    return None, None, None


def _try_generate_calls(client, question, system_prompt=None):

    for fn_name in (
        "generate_with_usage",
        "chat_with_usage",
        "complete_with_usage",
        "generate_raw",
    ):

        fn = getattr(client, fn_name, None)

        if callable(fn):

            try:

                return fn(question, system_prompt=system_prompt)

            except TypeError:

                continue

    kwargs_list = [
        {"return_usage": True},
        {"include_usage": True},
        {"with_usage": True},
        {"return_raw": True},
        {"raw": True},
    ]

    for kw in kwargs_list:

        try:

            return client.generate(question, system_prompt=system_prompt, **kw)

        except TypeError:

            continue

    return client.generate(question, system_prompt=system_prompt)


def call_cloud_with_usage(client, question, fallback_tokenizer, system_prompt=None):

    in_tok, out_tok = None, None

    token_source = "provider_usage"

    resp = _try_generate_calls(client, question, system_prompt=system_prompt)

    pred_ans = _extract_text_from_response(resp)

    if pred_ans is None:

        pred_ans = ""

    if isinstance(resp, tuple):

        if len(resp) >= 3:

            in_tok = _safe_int(resp[1])

            out_tok = _safe_int(resp[2])

        elif len(resp) == 2:

            i2, o2 = _extract_usage_from_obj(resp[1])

            in_tok = in_tok if in_tok is not None else i2

            out_tok = out_tok if out_tok is not None else o2

    if in_tok is None or out_tok is None:

        i2, o2 = _extract_usage_from_obj(resp)

        in_tok = in_tok if in_tok is not None else i2

        out_tok = out_tok if out_tok is not None else o2

    if in_tok is None or out_tok is None:

        i2, o2 = _extract_usage_from_json_text(resp)

        in_tok = in_tok if in_tok is not None else i2

        out_tok = out_tok if out_tok is not None else o2

    if in_tok is None or out_tok is None:

        i2, o2, src = _probe_client_side_usage(client)

        if i2 is not None and o2 is not None:

            in_tok, out_tok = i2, o2

            token_source = src

    if (
        (in_tok is None or out_tok is None)
        and hasattr(client, "count_tokens")
        and callable(client.count_tokens)
    ):

        try:

            if in_tok is None:

                in_tok = int(client.count_tokens(question))

            if out_tok is None:

                out_tok = int(client.count_tokens(pred_ans))

            token_source = "estimated_by_client_counter"

        except:

            pass

    if in_tok is None:

        in_tok = len(fallback_tokenizer.encode(question))

        token_source = "local_fallback"

    if out_tok is None:

        out_tok = len(fallback_tokenizer.encode(pred_ans))

        token_source = "local_fallback"

    if STRICT_PROVIDER_USAGE and token_source == "local_fallback":

        raise RuntimeError(
            "Provider usage unavailable. Please update cloud client to return usage "
            "(or expose last_usage/get_last_usage)."
        )

    return pred_ans, in_tok, out_tok, token_source


def main():

    print(
        f"=== Generating Cloud Cache for [{CURRENT_DATASET}] using [{CLOUD_PROVIDER}] ==="
    )

    print(f"Cache File: {CACHE_FILE}")

    existing_cache = {}

    if os.path.exists(CACHE_FILE):

        print("Loading existing cache...")

        with open(CACHE_FILE, "r", encoding="utf-8") as f:

            for line in f:

                try:

                    record = json.loads(line)

                    q = str(record.get("question", ""))

                    db_id = str(record.get("db_id", "")).strip()

                    key = record.get("cache_key") or (
                        f"{q}||{db_id}" if CURRENT_DATASET == "spider" else q
                    )

                    if key:

                        existing_cache[key] = record

                except:

                    pass

        print(f"Found {len(existing_cache)} existing records.")

    print("Loading Local Model (Qwen2.5-7B)...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, trust_remote_code=True
    ).to(device)

    model.eval()

    client = None

    if CLOUD_PROVIDER == "deepseek":

        client = DeepSeekClient()

    elif CLOUD_PROVIDER == "gemini":

        client = GeminiClient()

    else:

        raise ValueError("Unknown provider")

    print(f"Cloud Client ({CLOUD_PROVIDER}) initialized.")

    sql_prompt_generator = None

    sql_assembler = None

    if CURRENT_DATASET == "spider":

        tables_path = DATASET_CONFIG["spider"].get("tables")

        if tables_path and os.path.exists(tables_path):

            sql_prompt_generator = SQLPromptGenerator(tables_path)

            sql_assembler = QueryAssembler(sql_prompt_generator=sql_prompt_generator)

        else:

            print(f"[Warning] Spider tables.json not found: {tables_path}")

    test_data = load_data(CURRENT_DATASET)

    new_count = 0

    with open(CACHE_FILE, "a", encoding="utf-8") as f_out:

        for sample in tqdm(test_data, desc="Processing"):

            q, gt_list, query_meta = unpack_sample(sample)

            cache_key = build_cache_key(CURRENT_DATASET, q, query_meta)

            if cache_key in existing_cache:

                continue

            try:

                t0 = time.time()

                cloud_query = q

                system_prompt = None

                if CURRENT_DATASET == "spider" and sql_prompt_generator:

                    db_id = str(query_meta.get("db_id", "")).strip()

                    if not db_id:

                        print(f"[Skip] Missing db_id for question: {q[:80]}")

                        continue

                    if not sql_prompt_generator.has_db(db_id):

                        print(f"[Skip] db_id not found in tables.json: {db_id}")

                        continue

                    cloud_query, _ = sql_assembler.assemble_zero_shot(
                        q, query_meta=query_meta
                    )

                    system_prompt = None

                pred_ans, input_tokens, output_tokens, token_source = (
                    call_cloud_with_usage(
                        client, cloud_query, tokenizer, system_prompt=system_prompt
                    )
                )

                latency = time.time() - t0

                if CURRENT_DATASET == "spider":

                    is_correct = None

                else:

                    is_correct = llm_judge(
                        model, tokenizer, device, q, gt_list, pred_ans
                    )

                record = {
                    "cache_key": cache_key,
                    "question": q,
                    "gt_list": gt_list,
                    "db_id": query_meta.get("db_id", ""),
                    "cloud_pred": pred_ans,
                    "provider": CLOUD_PROVIDER,
                    "latency": latency,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "token_source": token_source,
                    "judge_correct": is_correct,
                    "timestamp": time.time(),
                }

                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                f_out.flush()

                new_count += 1

                time.sleep(0.5)

            except Exception as e:

                print(f"\n[Error] Failed query: {q[:20]}... | {e}")

                print(traceback.format_exc())

                time.sleep(2)

    print(f"\nDone. Added {new_count} new records to cache.")

    total_correct = 0

    count = 0

    with open(CACHE_FILE, "r", encoding="utf-8") as f:

        for line in f:

            rec = json.loads(line)

            if rec.get("judge_correct"):

                total_correct += 1

            count += 1

    if count > 0:

        print(f"Final Accuracy ({count} samples): {total_correct/count:.2%}")


if __name__ == "__main__":

    main()
