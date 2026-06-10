import torch

import numpy as np

import random

import gc

import copy

import time

from typing import Dict, Any, List, Tuple, Optional

from torch.utils.data import DataLoader

try:

    from peft import get_peft_model, LoraConfig, TaskType

except ImportError:

    raise ImportError("Please install peft: pip install peft")

from index import OnlineClusterIndex, EvictionPolicy

from assembler import QueryAssembler

from router import QueryRouter, RouteDecision

from cloud_client import DeepSeekClient

from gemini_client import GeminiClient


class FastLearner:

    def __init__(
        self,
        model,
        tokenizer,
        index: OnlineClusterIndex,
        router: QueryRouter,
        assembler: QueryAssembler,
        ppl_threshold: float = 1.5,
        cloud_provider: str = "deepseek",
        cloud_use_icl: bool = False,
        disable_fast_icl_for_icl_route: bool = False,
    ):

        self.model = model

        self.tokenizer = tokenizer

        self.index = index

        self.router = router

        self.assembler = assembler

        self.ppl_threshold = ppl_threshold

        self.slow_learner = SlowLearner(model, tokenizer, index, assembler, router)

        self.cloud_client = None

        self.cloud_provider = cloud_provider.lower()

        self.cloud_use_icl = cloud_use_icl

        self.disable_fast_icl_for_icl_route = bool(disable_fast_icl_for_icl_route)

        try:

            if self.cloud_provider == "gemini":

                self.cloud_client = GeminiClient()

                print("[FastLearner] Gemini Pro Client initialized.")

            elif self.cloud_provider == "deepseek":

                self.cloud_client = DeepSeekClient()

                print("[FastLearner] DeepSeek-V3 Client initialized.")

            else:

                print(f"[FastLearner] Unknown cloud provider: {cloud_provider}")

        except Exception as e:

            print(f"[FastLearner] Warning: Cloud client init failed ({e}).")

    def _get_cloud_reference_answer_from_cache(
        self, query_text: str, query_meta: Dict[str, Any] = None
    ) -> Optional[str]:

        if not self.cloud_client:

            return None

        if not (
            hasattr(self.cloud_client, "cache_map")
            or hasattr(self.cloud_client, "get_metrics")
        ):

            return None

        try:

            ref = self.cloud_client.generate(query_text, query_meta=query_meta)

            if ref is None:

                return None

            ref = str(ref).strip()

            return ref if ref else None

        except Exception:

            return None

    def predict_pipeline(
        self,
        query_text: str,
        ground_truth: str = None,
        query_meta: Dict[str, Any] = None,
    ) -> Dict[str, Any]:

        pipeline_start_ts = time.perf_counter()

        phase_embedding_s = 0.0

        phase_routing_s = 0.0

        phase_branch_exec_s = 0.0

        phase_index_insert_s = 0.0

        core_response_latency_s = 0.0

        branch_execution_detail = {
            "retrieval": 0.0,
            "assemble_icl": 0.0,
            "assemble_zero_shot": 0.0,
            "local_infer_tokenize": 0.0,
            "local_infer_generate": 0.0,
            "local_infer_decode_postprocess": 0.0,
            "local_infer_score": 0.0,
            "local_infer_total": 0.0,
            "cloud_generate": 0.0,
            "loss_compute": 0.0,
        }

        device = self.model.device

        all_evicted_info = []

        db_id = ""

        if isinstance(query_meta, dict):

            db_id = str(query_meta.get("db_id", "")).strip()

        is_sql_task = bool(db_id)

        local_input_tokens = 0

        local_output_tokens = 0

        embedding_start_ts = time.perf_counter()

        query_vec = self.slow_learner._get_query_embedding(query_text)

        phase_embedding_s = time.perf_counter() - embedding_start_ts

        routing_start_ts = time.perf_counter()

        route_res = self.router.route(query_vec, query_text=query_text)

        phase_routing_s = time.perf_counter() - routing_start_ts

        decision = route_res["decision"]

        selected_clusters = route_res.get("selected_clusters", [])

        dynamic_k = route_res.get("dynamic_k", 3)

        router_estimated_i = route_res["metrics"].get("I_query", 0.0)

        retrieval_profile = route_res.get("retrieval_profile", "default")

        retrieval_context = route_res.get("retrieval_context", {})

        final_answer = ""

        final_prompt_str = ""

        source = ""

        sorted_ids = []

        is_confident = False

        ppl = -1.0

        all_evicted_info = []

        def insert_and_prune(vec, content, loss, init_i):

            nonlocal phase_index_insert_s

            insert_start_ts = time.perf_counter()

            new_id, evicted_items = self.index.insert(
                vec, content, initial_loss=loss, initial_i=init_i
            )

            phase_index_insert_s += time.perf_counter() - insert_start_ts

            if evicted_items:

                evicted_ids = [item[0] for item in evicted_items]

                self.slow_learner.prune_history_by_eviction(evicted_ids)

                all_evicted_info.extend(evicted_items)

            return new_id

        if decision == RouteDecision.CLOUD_LLM:

            branch_start_ts = time.perf_counter()

            retrieval_start_ts = time.perf_counter()

            retrieval_res = self.router.retriever.retrieve(
                query_vec,
                selected_clusters,
                top_k=dynamic_k if dynamic_k > 0 else 1,
                query_text=query_text,
                index_obj=self.index,
                retrieval_profile=retrieval_profile,
                route_context=retrieval_context,
            )

            branch_execution_detail["retrieval"] += (
                time.perf_counter() - retrieval_start_ts
            )

            retrieved_exemplars = retrieval_res.get("exemplars", [])

            sorted_ids = [e["id"] for e in retrieved_exemplars]

            assemble_icl_start_ts = time.perf_counter()

            final_prompt_str, _ = self.assembler.assemble(
                query_text, retrieved_exemplars, query_meta=query_meta
            )

            branch_execution_detail["assemble_icl"] += (
                time.perf_counter() - assemble_icl_start_ts
            )

            assemble_zero_start_ts = time.perf_counter()

            direct_cloud_prompt, _ = self.assembler.assemble_zero_shot(
                query_text, query_meta=query_meta
            )

            branch_execution_detail["assemble_zero_shot"] += (
                time.perf_counter() - assemble_zero_start_ts
            )

            if self.cloud_client:

                if self.cloud_use_icl:

                    source = f"Cloud ({self.cloud_provider.title()} ICL)"

                    cloud_generate_start_ts = time.perf_counter()

                    if is_sql_task:

                        final_answer = self.cloud_client.generate(
                            query_text,
                            system_prompt=final_prompt_str,
                            query_meta=query_meta,
                        )

                    else:

                        final_answer = self.cloud_client.generate(
                            final_prompt_str, system_prompt="", query_meta=query_meta
                        )

                    branch_execution_detail["cloud_generate"] += (
                        time.perf_counter() - cloud_generate_start_ts
                    )

                else:

                    source = f"Cloud ({self.cloud_provider.title()} Zero-shot)"

                    cloud_system_prompt = direct_cloud_prompt if is_sql_task else None

                    cloud_generate_start_ts = time.perf_counter()

                    final_answer = self.cloud_client.generate(
                        query_text,
                        system_prompt=cloud_system_prompt,
                        query_meta=query_meta,
                    )

                    branch_execution_detail["cloud_generate"] += (
                        time.perf_counter() - cloud_generate_start_ts
                    )

            else:

                final_answer = "Error: Cloud Client Not Configured"

            branch_end_ts = time.perf_counter()

            phase_branch_exec_s = branch_end_ts - branch_start_ts

            core_response_latency_s = branch_end_ts - pipeline_start_ts

            loss_start_ts = time.perf_counter()

            current_loss = self.slow_learner._calculate_loss(
                final_prompt_str, final_answer
            )

            branch_execution_detail["loss_compute"] += (
                time.perf_counter() - loss_start_ts
            )

            new_self_id = insert_and_prune(
                query_vec,
                f"Question: {query_text}\nAnswer: {final_answer}",
                current_loss,
                router_estimated_i,
            )

            self.slow_learner.add_experience(
                query_text,
                final_answer,
                sorted_ids,
                self_id=new_self_id,
                query_meta=query_meta,
                answer_source="cloud",
            )

        elif decision == RouteDecision.EDGE_ICL:

            branch_start_ts = time.perf_counter()

            retrieval_start_ts = time.perf_counter()

            retrieval_res = self.router.retriever.retrieve(
                query_vec,
                selected_clusters,
                top_k=dynamic_k if dynamic_k > 0 else 1,
                query_text=query_text,
                index_obj=self.index,
                retrieval_profile=retrieval_profile,
                route_context=retrieval_context,
            )

            branch_execution_detail["retrieval"] += (
                time.perf_counter() - retrieval_start_ts
            )

            retrieved_exemplars = retrieval_res.get("exemplars", [])

            assemble_icl_start_ts = time.perf_counter()

            prompt_data = self.assembler.assemble(
                query_text, retrieved_exemplars, query_meta=query_meta
            )

            branch_execution_detail["assemble_icl"] += (
                time.perf_counter() - assemble_icl_start_ts
            )

            final_prompt_str = prompt_data[0]

            sorted_ids = [e["id"] for e in retrieved_exemplars]

            icl_route_direct_infer = bool(
                getattr(self, "disable_fast_icl_for_icl_route", False)
            )

            if icl_route_direct_infer:

                assemble_zero_start_ts = time.perf_counter()

                zero_shot_prompt, _ = self.assembler.assemble_zero_shot(
                    query_text, query_meta=query_meta
                )

                branch_execution_detail["assemble_zero_shot"] += (
                    time.perf_counter() - assemble_zero_start_ts
                )

                result = self.inference(
                    query_vec,
                    query_text,
                    (zero_shot_prompt, []),
                    sorted_exemplar_ids=sorted_ids,
                )

            else:

                result = self.inference(
                    query_vec, query_text, prompt_data, sorted_exemplar_ids=sorted_ids
                )

            inference_breakdown = result.get("inference_breakdown", {}) or {}

            for infer_key, infer_val in inference_breakdown.items():

                branch_key = f"local_infer_{infer_key}"

                if branch_key in branch_execution_detail:

                    branch_execution_detail[branch_key] += float(infer_val)

            ppl = result["ppl"]

            local_input_tokens = int(result.get("local_input_tokens", 0))

            local_output_tokens = int(result.get("local_output_tokens", 0))

            branch_end_ts = time.perf_counter()

            phase_branch_exec_s = branch_end_ts - branch_start_ts

            core_response_latency_s = branch_end_ts - pipeline_start_ts

            if result["is_confident"]:

                source = "Edge ICL (Confident)"

                if icl_route_direct_infer:

                    source = "Edge Direct (ICL-Routed Ablation)"

                final_answer = result["answer"]

                current_loss = result["gen_loss"]

                new_self_id = insert_and_prune(
                    query_vec,
                    f"Question: {query_text}\nAnswer: {final_answer}",
                    current_loss,
                    router_estimated_i,
                )

                cloud_ref_answer = self._get_cloud_reference_answer_from_cache(
                    query_text, query_meta=query_meta
                )

                self.slow_learner.add_experience(
                    query_text,
                    final_answer,
                    sorted_ids,
                    self_id=new_self_id,
                    query_meta=query_meta,
                    answer_source="local",
                    cloud_answer=cloud_ref_answer,
                )

            else:

                source = "Cloud (Offloaded from Edge)"

                if icl_route_direct_infer:

                    source = "Cloud (Offloaded from Edge Direct-Ablation)"

                if self.cloud_client:

                    if self.cloud_use_icl:

                        source = f"Cloud (Offload {self.cloud_provider.title()} ICL)"

                        cloud_generate_start_ts = time.perf_counter()

                        if is_sql_task:

                            final_answer = self.cloud_client.generate(
                                query_text,
                                system_prompt=final_prompt_str,
                                query_meta=query_meta,
                            )

                        else:

                            final_answer = self.cloud_client.generate(
                                final_prompt_str,
                                system_prompt="",
                                query_meta=query_meta,
                            )

                        branch_execution_detail["cloud_generate"] += (
                            time.perf_counter() - cloud_generate_start_ts
                        )

                    else:

                        source = (
                            f"Cloud (Offload {self.cloud_provider.title()} Zero-shot)"
                        )

                        assemble_zero_start_ts = time.perf_counter()

                        direct_cloud_prompt, _ = self.assembler.assemble_zero_shot(
                            query_text, query_meta=query_meta
                        )

                        branch_execution_detail["assemble_zero_shot"] += (
                            time.perf_counter() - assemble_zero_start_ts
                        )

                        cloud_system_prompt = (
                            direct_cloud_prompt if is_sql_task else None
                        )

                        cloud_generate_start_ts = time.perf_counter()

                        final_answer = self.cloud_client.generate(
                            query_text,
                            system_prompt=cloud_system_prompt,
                            query_meta=query_meta,
                        )

                        branch_execution_detail["cloud_generate"] += (
                            time.perf_counter() - cloud_generate_start_ts
                        )

                else:

                    final_answer = "Error: Cloud Client Not Configured"

                loss_start_ts = time.perf_counter()

                current_loss = self.slow_learner._calculate_loss(
                    final_prompt_str, final_answer
                )

                branch_execution_detail["loss_compute"] += (
                    time.perf_counter() - loss_start_ts
                )

                new_self_id = insert_and_prune(
                    query_vec,
                    f"Question: {query_text}\nAnswer: {final_answer}",
                    current_loss,
                    router_estimated_i,
                )

                self.slow_learner.add_experience(
                    query_text,
                    final_answer,
                    sorted_ids,
                    self_id=new_self_id,
                    query_meta=query_meta,
                    answer_source="cloud",
                )

        else:

            branch_start_ts = time.perf_counter()

            assemble_zero_start_ts = time.perf_counter()

            zero_shot_prompt, _ = self.assembler.assemble_zero_shot(
                query_text, query_meta=query_meta
            )

            branch_execution_detail["assemble_zero_shot"] += (
                time.perf_counter() - assemble_zero_start_ts
            )

            result = self.inference(
                query_vec, query_text, (zero_shot_prompt, []), sorted_exemplar_ids=[]
            )

            inference_breakdown = result.get("inference_breakdown", {}) or {}

            for infer_key, infer_val in inference_breakdown.items():

                branch_key = f"local_infer_{infer_key}"

                if branch_key in branch_execution_detail:

                    branch_execution_detail[branch_key] += float(infer_val)

            final_answer = result["answer"]

            ppl = result["ppl"]

            source = "Edge Direct"

            local_input_tokens = int(result.get("local_input_tokens", 0))

            local_output_tokens = int(result.get("local_output_tokens", 0))

            final_prompt_str = zero_shot_prompt

            branch_end_ts = time.perf_counter()

            phase_branch_exec_s = branch_end_ts - branch_start_ts

            core_response_latency_s = branch_end_ts - pipeline_start_ts

        current_time = time.time()

        icl_success_countable = (
            decision == RouteDecision.EDGE_ICL
            and "result" in locals()
            and result["is_confident"]
            and (not bool(getattr(self, "disable_fast_icl_for_icl_route", False)))
        )

        for eid in sorted_ids:

            ex_obj = self.index.get_exemplar(eid)

            if ex_obj:

                ex_obj.last_accessed = current_time

                if icl_success_countable:

                    ex_obj.success_count += 1

        pipeline_total_latency_s = time.perf_counter() - pipeline_start_ts

        latency_breakdown = {
            "query_embedding": phase_embedding_s,
            "routing": phase_routing_s,
            "branch_execution": phase_branch_exec_s,
            "branch_execution_detail": branch_execution_detail,
            "index_insertion": phase_index_insert_s,
        }

        return {
            "query": query_text,
            "answer": final_answer,
            "source": source,
            "ppl": ppl,
            "dynamic_k": dynamic_k,
            "route_decision": decision.value,
            "exemplar_ids": sorted_ids,
            "metrics": route_res.get("metrics", {}),
            "evicted_info": all_evicted_info,
            "local_input_tokens": local_input_tokens,
            "local_output_tokens": local_output_tokens,
            "prompt": final_prompt_str,
            "core_response_latency": core_response_latency_s,
            "pipeline_total_latency": pipeline_total_latency_s,
            "non_core_overhead": max(
                0.0, (pipeline_total_latency_s - core_response_latency_s)
            ),
            "latency_breakdown": latency_breakdown,
        }

    def inference(
        self,
        query_vec: np.ndarray,
        query_text: str,
        prompt_data: Tuple[str, List[Dict]],
        sorted_exemplar_ids: List[str] = None,
    ) -> Dict[str, Any]:

        final_prompt, metadata = prompt_data

        device = self.model.device

        tokenize_start_ts = time.perf_counter()

        inputs = self.tokenizer(final_prompt, return_tensors="pt").to(device)

        tokenize_s = time.perf_counter() - tokenize_start_ts

        generate_start_ts = time.perf_counter()

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                return_legacy_cache=True,
                output_scores=True,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        generate_s = time.perf_counter() - generate_start_ts

        input_len = int(inputs["input_ids"].shape[1])

        output_len = int(outputs.sequences.shape[1] - input_len)

        decode_start_ts = time.perf_counter()

        full_answer = self.tokenizer.decode(
            outputs.sequences[0][input_len:], skip_special_tokens=True
        )

        clean_answer = full_answer

        for p in [
            "---",
            "Example",
            "Question:",
            "System:",
            "Reference",
            "Instruction:",
        ]:

            if p in clean_answer:

                clean_answer = clean_answer.split(p)[0].strip()

        decode_s = time.perf_counter() - decode_start_ts

        score_start_ts = time.perf_counter()

        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        valid_scores = [s.item() for s in transition_scores[0] if s != -float("inf")]

        if valid_scores:

            avg_log_prob = np.mean(valid_scores)

            ppl = np.exp(-avg_log_prob)

            gen_loss = -avg_log_prob

        else:

            avg_log_prob = -10.0

            ppl = 10000.0

            gen_loss = 10.0

        score_s = time.perf_counter() - score_start_ts

        inference_breakdown = {
            "tokenize": tokenize_s,
            "generate": generate_s,
            "decode_postprocess": decode_s,
            "score": score_s,
            "total": tokenize_s + generate_s + decode_s + score_s,
        }

        is_confident = (ppl < self.ppl_threshold) and (len(clean_answer) > 0)

        return {
            "answer": clean_answer,
            "ppl": ppl,
            "gen_loss": gen_loss,
            "is_confident": is_confident,
            "action": "Return" if is_confident else "Offload",
            "local_input_tokens": input_len,
            "local_output_tokens": output_len,
            "inference_breakdown": inference_breakdown,
        }


class SlowLearner:

    def __init__(
        self,
        model,
        tokenizer,
        index: OnlineClusterIndex,
        assembler: QueryAssembler,
        router: QueryRouter,
    ):

        self.model = model

        self.tokenizer = tokenizer

        self.index = index

        self.assembler = assembler

        self.router = router

        self.daily_buffer = []

        self.history_storage = []

        self.lora_initialized = False

        self.enable_internalization_updates = True

    def set_internalization_update_enabled(self, enabled: bool):

        self.enable_internalization_updates = bool(enabled)

    def _normalize_answer_text(self, text: str) -> str:

        if text is None:

            return ""

        text = str(text).strip().lower()

        text = " ".join(text.split())

        for p in [".", ",", ";", ":", "!", "?"]:

            text = text.replace(p, "")

        return text

    def _quick_semantic_match(self, a: str, b: str) -> bool:

        na = self._normalize_answer_text(a)

        nb = self._normalize_answer_text(b)

        if not na or not nb:

            return False

        if na == nb:

            return True

        if len(na) > 4 and len(nb) > 4 and (na in nb or nb in na):

            return True

        ta = set(na.split())

        tb = set(nb.split())

        if not ta or not tb:

            return False

        inter = len(ta.intersection(tb))

        union = len(ta.union(tb))

        jaccard = inter / max(union, 1)

        return jaccard >= 0.7

    def _is_semantically_consistent(
        self, query: str, local_answer: str, cloud_answer: str
    ) -> bool:

        if self._quick_semantic_match(local_answer, cloud_answer):

            return True

        if not local_answer or not cloud_answer:

            return False

        judge_prompt = (
            "You are a strict semantic consistency judge.\n"
            f"Question: {query}\n"
            f"Answer A: {local_answer}\n"
            f"Answer B: {cloud_answer}\n"
            "Task: decide whether Answer A and Answer B are semantically equivalent to the question.\n"
            "Output only one token: Yes or No.\n"
            "Judgment:"
        )

        try:

            was_training = self.model.training

            self.model.eval()

            inputs = self.tokenizer(
                judge_prompt, return_tensors="pt", truncation=True, max_length=1024
            ).to(self.model.device)

            with torch.no_grad():

                out = self.model.generate(
                    **inputs,
                    max_new_tokens=6,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            verdict = (
                self.tokenizer.decode(
                    out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
                )
                .strip()
                .lower()
            )

            if was_training:

                self.model.train()

            return "yes" in verdict

        except Exception:

            return self._quick_semantic_match(local_answer, cloud_answer)

    def _reconcile_training_answers(
        self, training_data: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:

        stats = {
            "total": len(training_data),
            "cloud_direct_keep": 0,
            "local_total": 0,
            "local_keep": 0,
            "local_replaced": 0,
            "local_no_cloud_ref": 0,
        }

        reconciled = []

        for item in training_data:

            source = str(item.get("answer_source", "cloud") or "cloud").lower()

            ans = str(item.get("answer", "") or "")

            cloud_ans = str(item.get("cloud_answer", "") or "")

            if source.startswith("cloud"):

                stats["cloud_direct_keep"] += 1

                reconciled.append(item)

                continue

            stats["local_total"] += 1

            if not cloud_ans.strip():

                stats["local_no_cloud_ref"] += 1

                reconciled.append(item)

                continue

            is_consistent = self._is_semantically_consistent(
                item.get("query", ""), ans, cloud_ans
            )

            if is_consistent:

                stats["local_keep"] += 1

                reconciled.append(item)

            else:

                stats["local_replaced"] += 1

                new_item = copy.deepcopy(item)

                new_item["answer"] = cloud_ans

                new_item["answer_source"] = "cloud_relabel"

                reconciled.append(new_item)

        return reconciled, stats

    def optimize_pipeline(
        self,
        epochs: int = 1,
        learning_rate: float = 1e-4,
        max_train_samples: int = None,
    ) -> Dict:

        print(
            f"\n{'='*40}\n[SlowLearner] Starting Nightly Optimization Pipeline\n{'='*40}"
        )

        empty_res = {
            "train_report": [],
            "sparsity_report": [],
            "params": (None, None),
            "metrics": {"train_loop_time": 0.0, "update_i_time": 0.0},
        }

        if not self.daily_buffer and not self.history_storage:

            print("[SlowLearner] No data to learn. Aborting.")

            return empty_res

        train_report, train_metrics = self.fine_tune(
            epochs=epochs,
            learning_rate=learning_rate,
            max_train_samples=max_train_samples,
        )

        slope, intercept, sparsity_report = self.fit_sparsity_curve(sample_size=100)

        if slope is not None and intercept is not None:

            self.router.update_sparsity_params(slope, intercept)

        torch.cuda.empty_cache()

        gc.collect()

        print(f"[SlowLearner] Optimization Pipeline Completed.\n{'='*40}")

        return {
            "train_report": train_report,
            "sparsity_report": sparsity_report,
            "params": (slope, intercept),
            "metrics": train_metrics,
        }

    def fine_tune(
        self,
        epochs=1,
        batch_size=1,
        learning_rate=1e-4,
        tau: float = 1.0,
        noise_ratio: float = 0.15,
        max_train_samples: int = None,
    ):

        if not self.daily_buffer:

            print("[SlowLearner] Buffer empty.")

            return [], {"train_loop_time": 0.0, "update_i_time": 0.0}

        print(f"\n{'='*20} Slow Learning (Per-Exemplar Masking) {'='*20}")

        torch.cuda.empty_cache()

        gc.collect()

        training_data = self._get_training_batch(ratio=0.2)

        if max_train_samples == 0:

            print("[SlowLearner] Max train samples set to 0, skipping training.")

            return [], {"train_loop_time": 0.0, "update_i_time": 0.0}

        if (
            max_train_samples is not None
            and max_train_samples > 0
            and len(training_data) > max_train_samples
        ):

            training_data = training_data[-max_train_samples:]

            print(f"[SlowLearner] Capped training samples to {len(training_data)}")

        training_data, reconcile_stats = self._reconcile_training_answers(training_data)

        print(
            "[SlowLearner][Reconcile] "
            f"total={reconcile_stats['total']}, "
            f"cloud_keep={reconcile_stats['cloud_direct_keep']}, "
            f"local_total={reconcile_stats['local_total']}, "
            f"local_keep={reconcile_stats['local_keep']}, "
            f"local_replaced={reconcile_stats['local_replaced']}, "
            f"local_no_cloud_ref={reconcile_stats['local_no_cloud_ref']}"
        )

        involved_ids = set()

        for item in training_data:

            for eid in item["exemplar_ids"]:

                involved_ids.add(eid)

        pre_i_snapshot = {}

        id_to_text_map = {}

        for eid in involved_ids:

            exemplar = self.index.get_exemplar(eid)

            if exemplar:

                pre_i_snapshot[eid] = exemplar.internalization_score

                content = self.index.cache.get(eid)

                id_to_text_map[eid] = content if content else "[Content Lost]"

            else:

                pre_i_snapshot[eid] = 0.0

                id_to_text_map[eid] = "[Not in Index]"

        processed_batch = []

        print(f"[Masking] Calculating individual mask probabilities...")

        for item in training_data:

            original_ids = item["exemplar_ids"]

            kept_ids = []

            for eid in original_ids:

                current_i = 0.0

                exemplar_obj = self.index.get_exemplar(eid)

                if exemplar_obj is not None:

                    current_i = exemplar_obj.internalization_score

                mask_prob = 0.8 * current_i + 0.1

                if random.random() >= mask_prob:

                    kept_ids.append(eid)

            processed_batch.append(
                {
                    "query": item["query"],
                    "answer": item["answer"],
                    "kept_ids": kept_ids,
                    "query_meta": item.get("query_meta"),
                }
            )

        print(f"[SlowLearner] Training on {len(processed_batch)} samples.")

        self._prepare_lora()

        self.model.train()

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)

        embedding_layer = self.model.get_input_embeddings()

        total_train_loop_time = 0.0

        total_update_i_time = 0.0

        total_prompt_assembly_time = 0.0

        train_loop_start_ts = time.perf_counter()

        for epoch in range(epochs):

            total_loss = 0

            for step, item in enumerate(processed_batch):

                query = item["query"]

                answer = item["answer"]

                kept_ids = item["kept_ids"]

                query_meta = item.get("query_meta")

                assembly_start_ts = time.perf_counter()

                current_prompt, current_metadata = self.assembler.assemble_from_ids(
                    query, kept_ids, self.index.cache, query_meta=query_meta
                )

                total_prompt_assembly_time += time.perf_counter() - assembly_start_ts

                full_text = current_prompt + answer + self.tokenizer.eos_token

                enc = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=1024,
                )

                input_ids = enc.input_ids.to(self.model.device)

                offset_mapping = enc.offset_mapping[0].cpu().numpy()

                prompt_enc = self.tokenizer(
                    current_prompt, return_tensors="pt", add_special_tokens=False
                )

                prompt_len = prompt_enc.input_ids.shape[1]

                labels = input_ids.clone()

                if prompt_len < labels.shape[1]:

                    labels[:, :prompt_len] = -100

                else:

                    labels[:] = -100

                if (labels != -100).sum() == 0:

                    continue

                inputs_embeds = embedding_layer(input_ids)

                inputs_embeds.requires_grad_(True)

                inputs_embeds.retain_grad()

                outputs = self.model(inputs_embeds=inputs_embeds, labels=labels)

                loss = outputs.loss

                if torch.isnan(loss):

                    print(
                        f"[Warning] NaN Loss detected at step {step}, skipping backward."
                    )

                    inputs_embeds.grad = None

                    del outputs, loss, inputs_embeds

                    torch.cuda.empty_cache()

                    continue

                optimizer.zero_grad()

                loss.backward()

                update_i_start_ts = time.perf_counter()

                if self.enable_internalization_updates:

                    if self.index.policy == EvictionPolicy.PROPOSED:

                        if inputs_embeds.grad is not None and current_metadata:

                            self._update_i_by_gradient(
                                inputs_embeds_grad=inputs_embeds.grad,
                                metadata=current_metadata,
                                offset_mapping=offset_mapping,
                                tau=tau,
                                noise_ratio=noise_ratio,
                            )

                    elif self.index.policy == EvictionPolicy.I_PPL:

                        self._update_i_by_ppl(full_text, current_metadata, tau)

                    elif self.index.policy == EvictionPolicy.I_IFD:

                        self._update_i_by_ifd(
                            query, answer, kept_ids, tau, query_meta=query_meta
                        )

                total_update_i_time += time.perf_counter() - update_i_start_ts

                optimizer.step()

                total_loss += loss.item()

                inputs_embeds.grad = None

            print(
                f"[Epoch {epoch+1}] Avg Loss: {total_loss / len(processed_batch):.4f}"
            )

        total_train_loop_time = time.perf_counter() - train_loop_start_ts

        report = []

        for item in processed_batch:

            entry = {
                "query": item["query"],
                "answer": item["answer"],
                "query_meta": item.get("query_meta"),
                "kept_contexts": [],
            }

            for eid in item["kept_ids"]:

                old_i = pre_i_snapshot.get(eid, 0.0)

                ex = self.index.get_exemplar(eid)

                new_i = ex.internalization_score if ex else 0.0

                text_content = id_to_text_map.get(eid, "")

                entry["kept_contexts"].append(
                    {"id": eid, "text": text_content, "old_i": old_i, "new_i": new_i}
                )

            report.append(entry)

        return report, {
            "train_loop_time": total_train_loop_time,
            "update_i_time": total_update_i_time,
            "prompt_assembly_time": total_prompt_assembly_time,
        }

    def _update_i_by_gradient(
        self, inputs_embeds_grad, metadata, offset_mapping, tau, noise_ratio
    ):

        grad_norms = torch.norm(inputs_embeds_grad[0], dim=1).cpu().numpy()

        global_grad_norm = np.mean(grad_norms)

        if global_grad_norm < 1e-9:

            global_grad_norm = 1e-9

        noise_floor = global_grad_norm * noise_ratio

        for meta in metadata:

            eid = meta["id"]

            char_span = meta["char_span"]

            token_indices = self._map_char_span_to_token_indices(
                offset_mapping, char_span
            )

            if token_indices:

                segment_grads = grad_norms[token_indices]

                raw_sensitivity = np.mean(segment_grads)

                adjusted_sensitivity = max(0.0, raw_sensitivity - noise_floor)

                instant_i = np.exp(-adjusted_sensitivity / tau)

                self._apply_ema_update(eid, instant_i)

    def _update_i_by_ppl(self, full_text, metadata, tau):

        inputs = self.tokenizer(full_text, return_tensors="pt").to(self.model.device)

        labels = inputs.input_ids.clone()

        with torch.no_grad():

            outputs = self.model(**inputs, labels=labels)

            logits = outputs.logits[..., :-1, :].contiguous()

            shift_labels = labels[..., 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

            token_losses = loss_fct(
                logits.view(-1, logits.size(-1)), shift_labels.view(-1)
            )

            token_losses = token_losses.view(1, -1)

        enc = self.tokenizer(
            full_text, return_tensors="pt", return_offsets_mapping=True
        )

        offset_mapping = enc.offset_mapping[0].cpu().numpy()

        for meta in metadata:

            eid = meta["id"]

            char_span = meta["char_span"]

            token_indices = self._map_char_span_to_token_indices(
                offset_mapping, char_span
            )

            if token_indices:

                loss_indices = [idx - 1 for idx in token_indices if idx > 0]

                if loss_indices:

                    context_loss = token_losses[0, loss_indices].mean().item()

                    sensitivity_st = context_loss

                    instant_i = np.exp(-sensitivity_st / tau)

                    self._apply_ema_update(eid, instant_i)

    def _update_i_by_ifd(
        self,
        query: str,
        answer: str,
        kept_ids: List[str],
        tau: float,
        query_meta: Dict[str, Any] = None,
    ):

        if not kept_ids:

            return

        prompt_full, _ = self.assembler.assemble_from_ids(
            query, kept_ids, self.index.cache, query_meta=query_meta
        )

        loss_full = self._calculate_loss(prompt_full, answer)

        for target_eid in kept_ids:

            subset_ids = [eid for eid in kept_ids if eid != target_eid]

            prompt_loo, _ = self.assembler.assemble_from_ids(
                query, subset_ids, self.index.cache, query_meta=query_meta
            )

            loss_loo = self._calculate_loss(prompt_loo, answer)

            delta_loss = loss_loo - loss_full

            sensitivity_st = max(0.0, delta_loss)

            instant_i = np.exp(-sensitivity_st / tau)

            self._apply_ema_update(target_eid, instant_i)

    def _apply_ema_update(self, eid, instant_i, alpha=0.5):

        exemplar = self.index.get_exemplar(eid)

        if exemplar:

            exemplar.internalization_score = (
                alpha * exemplar.internalization_score + (1 - alpha) * instant_i
            )

    def add_experience(
        self,
        query: str,
        answer: str,
        exemplar_ids: List[str],
        self_id: str = None,
        query_meta: Dict[str, Any] = None,
        answer_source: str = "cloud",
        cloud_answer: Optional[str] = None,
    ):

        eids = exemplar_ids if exemplar_ids else []

        self.daily_buffer.append(
            {
                "query": query,
                "answer": answer,
                "exemplar_ids": eids,
                "self_id": self_id,
                "query_meta": query_meta or {},
                "answer_source": answer_source,
                "cloud_answer": cloud_answer,
            }
        )

    def _prepare_lora(self):

        if self.lora_initialized:

            return

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=64,
            lora_alpha=128,
            lora_dropout=0.1,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        if hasattr(self.model, "enable_input_require_grads"):

            self.model.enable_input_require_grads()

        self.model = get_peft_model(self.model, peft_config)

        if hasattr(self.model, "gradient_checkpointing_enable"):

            self.model.gradient_checkpointing_enable()

        self.lora_initialized = True

    def _get_training_batch(self, ratio: float = 0.2):

        self.history_storage.extend(copy.deepcopy(self.daily_buffer))

        current_data = self.daily_buffer

        historical_pool = (
            self.history_storage[: -len(current_data)]
            if len(self.history_storage) > len(current_data)
            else []
        )

        replay_data = []

        if historical_pool:

            replay_count = int(len(current_data) * ratio)

            if replay_count > 0:

                replay_data = random.sample(
                    historical_pool, min(len(historical_pool), replay_count)
                )

        mixed_data = current_data + replay_data

        random.shuffle(mixed_data)

        self.daily_buffer = []

        return mixed_data

    def _map_char_span_to_token_indices(self, offset_mapping, char_span):

        start_char, end_char = char_span

        token_indices = []

        for idx, (token_start, token_end) in enumerate(offset_mapping):

            if token_start == token_end:

                continue

            token_center = (token_start + token_end) / 2

            if start_char <= token_center < end_char:

                token_indices.append(idx)

        return token_indices

    def _get_query_embedding(self, text: str):

        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=1024, truncation=True
        ).to(self.model.device)

        with torch.no_grad():

            outputs = self.model(inputs["input_ids"], output_hidden_states=True)

            last_hidden_state = outputs.hidden_states[-1]

            vec = last_hidden_state.mean(dim=1)

            return vec.to(torch.float32).cpu().numpy().flatten()

    def _calculate_loss(self, prompt: str, answer: str) -> float:

        full_text = prompt + answer + self.tokenizer.eos_token

        inputs = self.tokenizer(
            full_text, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.model.device)

        prompt_enc = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )

        prompt_len = prompt_enc.input_ids.shape[1]

        labels = inputs.input_ids.clone()

        if prompt_len < labels.shape[1]:

            labels[:, :prompt_len] = -100

        else:

            labels[:] = -100

        with torch.no_grad():

            outputs = self.model(**inputs, labels=labels)

        return outputs.loss.item()

    def fit_sparsity_curve(
        self,
        sample_size: int = 20,
        loss_tolerance: float = 0.05,
        min_context_threshold: int = 1,
    ) -> Tuple[float, float, List[Dict]]:

        data_source = (
            self.history_storage if self.history_storage else self.daily_buffer
        )

        if not data_source:

            return None, None, []

        valid_samples = [item for item in data_source if item["exemplar_ids"]]

        if not valid_samples:

            return None, None, []

        samples = random.sample(valid_samples, min(len(valid_samples), sample_size))

        data_points_i = []

        data_points_k = []

        report = []

        samples_to_remove = []

        self.model.eval()

        for item in samples:

            query = item["query"]

            answer = item["answer"]

            original_ids = item["exemplar_ids"]

            self_id = item.get("self_id")

            query_i = 0.0

            found_real_i = False

            if self_id:

                ex_obj = self.index.get_exemplar(self_id)

                if ex_obj:

                    query_i = ex_obj.internalization_score

                    found_real_i = True

            if not found_real_i:

                print(
                    f"[Sparsity] Sample Query I not found in Index for query: {query}!!!"
                )

                q_vec = self._get_query_embedding(query)

                norm = np.linalg.norm(q_vec)

                if norm > 1e-9:

                    q_vec = q_vec / norm

                query_i, _ = self.index.calculate_query_internalization(
                    q_vec, query_text=query
                )

            query_meta = item.get("query_meta")

            prompt_full, _ = self.assembler.assemble_from_ids(
                query, original_ids, self.index.cache, query_meta=query_meta
            )

            base_loss = self._calculate_loss(prompt_full, answer)

            optimal_k = len(original_ids)

            current_ids = original_ids.copy()

            final_loss = base_loss

            while len(current_ids) > 0:

                trial_ids = current_ids[:-1]

                if not trial_ids:

                    prompt_trial, _ = self.assembler.assemble_from_ids(
                        query, [], self.index.cache, query_meta=query_meta
                    )

                else:

                    prompt_trial, _ = self.assembler.assemble_from_ids(
                        query, trial_ids, self.index.cache, query_meta=query_meta
                    )

                trial_loss = self._calculate_loss(prompt_trial, answer)

                loss_increase = (trial_loss - base_loss) / (base_loss + 1e-6)

                if loss_increase <= loss_tolerance:

                    current_ids = trial_ids

                    optimal_k = len(current_ids)

                    final_loss = trial_loss

                else:

                    break

            data_points_i.append(query_i)

            data_points_k.append(optimal_k)

            if optimal_k < min_context_threshold:

                samples_to_remove.append(item)

            report.append(
                {
                    "query": query,
                    "internalization": query_i,
                    "source": "Index(Exact)" if found_real_i else "Estimate(Neighbor)",
                    "optimal_k": optimal_k,
                }
            )

        if samples_to_remove:

            remove_ids = {id(x) for x in samples_to_remove}

            initial_hist_len = len(self.history_storage)

            self.history_storage = [
                x for x in self.history_storage if id(x) not in remove_ids
            ]

            self.daily_buffer = [
                x for x in self.daily_buffer if id(x) not in remove_ids
            ]

            print(
                f"[Sparsity] Pruned {len(samples_to_remove)} samples from history (Optimal K < {min_context_threshold})."
            )

        if len(data_points_i) < 2:

            return None, None, report

        slope, intercept = np.polyfit(data_points_i, data_points_k, 1)

        print(f"[Sparsity] Fitted Curve: K = {slope:.2f} * I + {intercept:.2f}")

        return slope, intercept, report

    def prune_history_by_eviction(
        self, evicted_ids: List[str], min_context_threshold: int = 1
    ):

        if not evicted_ids:

            return

        evicted_set = set(evicted_ids)

        new_history = []

        removed_count = 0

        pruned_contexts = 0

        all_data_sources = [self.history_storage, self.daily_buffer]

        for source_list in all_data_sources:

            temp_list = []

            for item in source_list:

                original_ids = item["exemplar_ids"]

                new_ids = [eid for eid in original_ids if eid not in evicted_set]

                if len(new_ids) < len(original_ids):

                    pruned_contexts += 1

                if len(new_ids) < min_context_threshold:

                    removed_count += 1

                    continue

                item["exemplar_ids"] = new_ids

                temp_list.append(item)

            source_list[:] = temp_list

        if pruned_contexts > 0 or removed_count > 0:

            print(
                f"[SlowLearner] Eviction Cleanup: Cleaned {pruned_contexts} samples context, Removed {removed_count} samples (Context < {min_context_threshold})."
            )

    def prune_history_by_sparsity(self, slope: float, intercept: float, max_k: int = 7):

        print(
            f"[SlowLearner] Applying Sparsity Update to History (Slope={slope:.2f}, Intercept={intercept:.2f})..."
        )

        updates_count = 0

        for item in self.history_storage:

            original_ids = item["exemplar_ids"]

            if not original_ids:

                continue

            q_vec = self._get_query_embedding(item["query"])

            top1_sim = 0.0

            exemplar_objs = []

            valid_ids = []

            for eid in original_ids:

                ex_obj = self.index.get_exemplar(eid)

                if ex_obj:

                    valid_ids.append(eid)

                    exemplar_objs.append(ex_obj)

            if not exemplar_objs:

                continue

            top1_sim = np.dot(q_vec, exemplar_objs[0].vector)

            sim_scaled = max(0, (top1_sim - 0.8) / 0.2)

            i_avg = sum(e.internalization_score for e in exemplar_objs) / len(
                exemplar_objs
            )

            mastery = sim_scaled * i_avg

            target_k = int(slope * mastery + intercept)

            target_k = max(0, min(target_k, max_k))

            if len(valid_ids) > target_k:

                item["exemplar_ids"] = valid_ids[:target_k]

                updates_count += 1

            else:

                item["exemplar_ids"] = valid_ids

        print(
            f"[SlowLearner] Sparsity Update: Optimized context for {updates_count} historical samples."
        )
