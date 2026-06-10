import torch

import numpy as np

import os

import time

import json

import ast

import gc

import random

import copy

from transformers import AutoTokenizer, AutoModelForCausalLM

from datasets import load_dataset

from index import OnlineClusterIndex, ExemplarCache, ColdStartUtil

from router import QueryRouter, RouteDecision, RetrievalStatus

from assembler import QueryAssembler

from learner import FastLearner


def get_embedding(text, tokenizer, model, device):

    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True).to(
        device
    )

    with torch.no_grad():

        outputs = model(**inputs, output_hidden_states=True)

        mean_embedding = outputs.hidden_states[-1].mean(dim=1)

        return mean_embedding.cpu().numpy()[0]


def calculate_real_loss(text, tokenizer, model, device):

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(
        device
    )

    with torch.no_grad():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"],
        )

    return outputs.loss.item()


def update_internalization_with_real_loss(index, exemplar_id, real_loss):

    initial_i = ColdStartUtil.calculate_internalization(real_loss, lambda_val=6.0)

    for cluster in index.clusters:

        for member in cluster.members:

            if member.id == exemplar_id:

                member.internalization_score = initial_i

                return initial_i

    return 0.0


def parse_golden_answers(row):

    raw_str = row["possible_answers"]

    try:

        parsed = ast.literal_eval(raw_str)

        if isinstance(parsed, list):

            return parsed

        return [raw_str]

    except:

        clean = raw_str.strip("[]'\"")

        return [item.strip().strip("'\"") for item in clean.split(",")]


def check_correctness(prediction, golden_answers):

    pred_lower = prediction.lower()

    for ans in golden_answers:

        if ans.lower() in pred_lower:

            return True

    return False


def get_exemplar_info(index, eid):

    for c in index.clusters:

        for m in c.members:

            if m.id == eid:

                content = index.cache.get(eid)

                return m.internalization_score, content

    return 0.0, ""


def generate_query_variations(model, tokenizer, source_rows, device, day_seed):

    varied_rows = []

    print(
        f"\n[Data Gen] Generating {len(source_rows)} query variations for Day {day_seed}..."
    )

    random.seed(day_seed)

    for row in source_rows:

        original_q = row["question"]

        prompt = (
            f"System: Paraphrase the user's question. Keep the meaning exactly the same but change the wording slightly.\n"
            f"User: {original_q}\n"
            f"Assistant:"
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():

            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )

        output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "Assistant:" in output_text:

            new_q = output_text.split("Assistant:")[-1].strip()

        else:

            new_q = output_text.replace(prompt, "").strip()

        new_q = new_q.split("\n")[0].strip()

        if new_q.startswith('"') and new_q.endswith('"'):

            new_q = new_q[1:-1]

        if len(new_q) < 5:

            new_q = original_q

        new_row = copy.deepcopy(row)

        new_row["question"] = new_q

        new_row["original_question"] = original_q

        varied_rows.append(new_row)

        if len(varied_rows) <= 3:

            print(f'  Orig: "{original_q}" -> Var: "{new_q}"')

    return varied_rows


def main():

    MODEL_PATH = os.path.join("..", "models", "Qwen2.5-1.5B-Instruct")

    DATASET_PATH = os.path.join("..", "data", "popqa", "test.tsv")

    HISTORY_SIZE = 60

    TEST_SIZE = 10

    NUM_DAYS = 2

    MAX_CAPACITY = HISTORY_SIZE

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Running Validation Pipeline on: {device}")

    print(
        f"Config: History={HISTORY_SIZE}, Capacity={MAX_CAPACITY} (Tight constraint to trigger eviction)"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float16, device_map="auto"
    )

    full_dataset = load_dataset(
        "csv", data_files=DATASET_PATH, delimiter="\t", split="train"
    )

    shuffled_dataset = full_dataset.shuffle(seed=42)

    dataset_history = shuffled_dataset.select(range(HISTORY_SIZE))

    dataset_daily_test = shuffled_dataset.select(
        range(HISTORY_SIZE, HISTORY_SIZE + TEST_SIZE)
    )

    cache = ExemplarCache()

    index = OnlineClusterIndex(
        cache,
        similarity_threshold=0.96,
        vector_dim=model.config.hidden_size,
        max_capacity=MAX_CAPACITY,
    )

    router = QueryRouter(
        index,
        threshold_direct=0.6,
        threshold_icl=0.3,
        min_cluster_samples=5,
        retrieval_min_sim=0.75,
        sim_scale_base=0.80,
    )

    assembler = QueryAssembler(instruction="Answer the question concisely.")

    learner = FastLearner(model, tokenizer, index, assembler, ppl_threshold=1.8)

    print(f"\n{'='*60}\n[Day 0] Initialization\n{'='*60}")

    for i, row in enumerate(dataset_history):

        query = row["question"]

        answers = parse_golden_answers(row)

        clean_answer = answers[0].strip()

        if clean_answer.startswith('"') and clean_answer.endswith('"'):

            clean_answer = clean_answer[1:-1]

        qa_content = f"Question: {query}\nAnswer: {clean_answer}"

        vec = get_embedding(query, tokenizer, model, device)

        eid, evicted_ids = index.insert(vec, qa_content)

        if evicted_ids:

            print(f"Warning: Unexpected eviction during init: {len(evicted_ids)}")

        real_loss = calculate_real_loss(query, tokenizer, model, device)

        update_internalization_with_real_loss(index, eid, real_loss)

    print(f">>> Index Ready. Size: {index.total_exemplars}/{MAX_CAPACITY}")

    for day in range(1, NUM_DAYS + 1):

        print(f"\n{'#'*30} DAY {day} {'#'*30}")

        torch.cuda.empty_cache()

        gc.collect()

        print(f"\n--- Daytime: Fast Learning ---")

        for i, row in enumerate(dataset_daily_test):

            query_text = row["question"]

            golden_answers = parse_golden_answers(row)

            ground_truth = golden_answers[0]

            query_vec = get_embedding(query_text, tokenizer, model, device)

            route_res = router.route(query_vec)

            decision = route_res["decision"]

            current_evicted_ids = []

            if decision == RouteDecision.CLOUD_LLM:

                cloud_answer = ground_truth

                dynamic_k = route_res.get("dynamic_k", 3)

                train_ret_res = router.retriever.retrieve(
                    query_vec, route_res["selected_clusters"], top_k=max(2, dynamic_k)
                )

                train_ids = (
                    [ex["id"] for ex in train_ret_res["exemplars"]]
                    if train_ret_res["status"] == RetrievalStatus.SUCCESS
                    else []
                )

                learner.slow_learner.add_experience(query_text, cloud_answer, train_ids)

                cached_content = f"Question: {query_text}\nAnswer: {cloud_answer}"

                eid, evicted_ids = index.insert(query_vec, cached_content)

                current_evicted_ids.extend(evicted_ids)

                print(
                    f"{i+1:<3} | CLOUD  | Added to Trainer (Ctx: {len(train_ids)}) | Evicted: {len(evicted_ids)}"
                )

            else:

                prompt_data = None

                current_ids = []

                train_flag = True

                if decision == RouteDecision.EDGE_DIRECT:

                    prompt_data = assembler.assemble(query_text, [])

                    train_flag = False

                elif decision == RouteDecision.EDGE_ICL:

                    clusters = route_res["selected_clusters"]

                    dynamic_k = route_res.get("dynamic_k", 3)

                    ret_res = router.retriever.retrieve(
                        query_vec, clusters, top_k=max(1, dynamic_k)
                    )

                    if ret_res["status"] == RetrievalStatus.SUCCESS:

                        exemplars = ret_res["exemplars"]

                        prompt_data = assembler.assemble(query_text, exemplars)

                        current_ids = [ex["id"] for ex in exemplars]

                    else:

                        prompt_data = assembler.assemble(query_text, [])

                if prompt_data:

                    result = learner.inference(query_vec, query_text, prompt_data)

                    pred_answer = result["answer"]

                    prev_buffer_size = len(learner.slow_learner.daily_buffer)

                    if decision == RouteDecision.EDGE_DIRECT and result["is_confident"]:

                        pass

                    elif decision == RouteDecision.EDGE_ICL:

                        learner.slow_learner.add_experience(
                            query_text, ground_truth, current_ids
                        )

                    if not result["is_confident"]:

                        cached_content = (
                            f"Question: {query_text}\nAnswer: {ground_truth}"
                        )

                        eid, evicted_ids = index.insert(query_vec, cached_content)

                        current_evicted_ids.extend(evicted_ids)

                        learner.slow_learner.add_experience(
                            query_text, ground_truth, current_ids
                        )

                    new_buffer_size = len(learner.slow_learner.daily_buffer)

                    added = new_buffer_size - prev_buffer_size

                    status = (
                        "Correct"
                        if check_correctness(pred_answer, golden_answers)
                        else "Wrong"
                    )

                    print(
                        f"{i+1:<3} | {decision.value[:6]} | {status:<7} | Added to Trainer: {added} | Evicted: {len(current_evicted_ids)}"
                    )

            if current_evicted_ids:

                print(
                    f"    >>> [System] Eviction Triggered! Cleaning up {len(current_evicted_ids)} IDs from training history..."
                )

                learner.slow_learner.prune_history_by_eviction(
                    current_evicted_ids, min_context_threshold=1
                )

        print(f"\n--- Nighttime: Slow Learning ---")

        slow_learner = learner.slow_learner

        if slow_learner.daily_buffer:

            sample = slow_learner.daily_buffer[0]

            print(f"[Audit] Checking Random Training Sample:")

            print(f"  Query: \"{sample['query'][:40]}...\"")

            print(
                f"  Label: \"{sample['answer'][:40]}...\" (Must be Golden/Cloud Answer)"
            )

            print(f"  Context IDs: {len(sample['exemplar_ids'])}")

        if len(slow_learner.daily_buffer) > 0:

            slow_learner.fine_tune(
                epochs=1, batch_size=1, learning_rate=2e-4, tau=1.0, noise_ratio=0.15
            )

            slope, intercept = slow_learner.fit_sparsity_curve(sample_size=20)

            if slope is not None:

                router.update_sparsity_params(slope, intercept)

                total_ctx_len_before = sum(
                    len(x["exemplar_ids"]) for x in slow_learner.history_storage
                )

                slow_learner.prune_history_by_sparsity(
                    slope, intercept, max_k=router.max_k
                )

                total_ctx_len_after = sum(
                    len(x["exemplar_ids"]) for x in slow_learner.history_storage
                )

                print(f"[Audit] Sparsity Pruning Result:")

                print(
                    f"  Total Context Vectors: {total_ctx_len_before} -> {total_ctx_len_after}"
                )

                if total_ctx_len_after < total_ctx_len_before:

                    print("  -> [Success] History pruned successfully.")

                else:

                    print("  -> [Note] No pruning needed (or K increased).")

        else:

            print("No data to learn.")


if __name__ == "__main__":

    main()
