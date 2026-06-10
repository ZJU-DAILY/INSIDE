import os

import torch

import numpy as np

import uuid

import heapq

import math

import csv

import re

import random

import pickle

import time

import spacy

from enum import Enum

from collections import Counter, defaultdict

from typing import List, Dict, Optional, Tuple, Any, Set

try:

    from tqdm import tqdm

except ImportError:

    def tqdm(iterable, desc=""):

        return iterable


class ExemplarCache:

    def __init__(self):

        self._store: Dict[str, str] = {}

    def put(self, exemplar_id: str, content: str):

        self._store[exemplar_id] = content

    def get(self, exemplar_id: str) -> Optional[str]:

        return self._store.get(exemplar_id)

    def delete(self, exemplar_id: str):

        if exemplar_id in self._store:

            del self._store[exemplar_id]

    def size(self):

        return len(self._store)


class EvictionPolicy(Enum):

    PROPOSED = "Proposed (Gradient-I)"

    LRU = "Least Recently Used"

    DIVERSITY = "Semantic Diversity (Remove Redundant)"

    IC_CACHE = "IC-Cache (Knapsack Freq/Len)"

    I_PPL = "Internalization via Perplexity"

    I_IFD = "Internalization via IFD"


class Exemplar:

    def __init__(self, vector: np.ndarray, exemplar_id: str):

        self.id = exemplar_id

        self.vector = vector

        self.internalization_score = 0.0

        self.cluster_distance = 0.0

        self.keywords: Set[str] = set()

        self.last_accessed = time.time()

        self.success_count = 0

        self.content_length = 0


class VectorCluster:

    def __init__(self, cluster_id: int, init_vector: np.ndarray):

        self.cluster_id = cluster_id

        self.centroid = init_vector.copy()

        self.members: List[Exemplar] = []

        self.keyword_counts: Counter = Counter()

        self.keyword_to_member_ids = defaultdict(list)

    def add_member(self, exemplar: Exemplar, distance: float):

        self.members.append(exemplar)

        exemplar.cluster_distance = distance

        for k in exemplar.keywords:

            self.keyword_to_member_ids[k].append(exemplar.id)

        n = len(self.members)

        new_centroid = (self.centroid * (n - 1) + exemplar.vector) / n

        norm = np.linalg.norm(new_centroid)

        if norm > 0:

            self.centroid = new_centroid / norm

    def remove_members_batch(self, evictions: List[Tuple[str, Optional[Set[str]]]]):

        remove_ids = {eid for eid, _ in evictions}

        self.members = [m for m in self.members if m.id not in remove_ids]

        all_removed_keywords = set()

        for eid, exemplar_keywords in evictions:

            if exemplar_keywords:

                for k in exemplar_keywords:

                    all_removed_keywords.add(k)

                    if k in self.keyword_counts:

                        self.keyword_counts[k] -= 1

                        if self.keyword_counts[k] <= 0:

                            del self.keyword_counts[k]

        for k in all_removed_keywords:

            if k in self.keyword_to_member_ids:

                self.keyword_to_member_ids[k] = [
                    mid
                    for mid in self.keyword_to_member_ids[k]
                    if mid not in remove_ids
                ]

                if not self.keyword_to_member_ids[k]:

                    del self.keyword_to_member_ids[k]

        if self.members:

            vectors = np.stack([m.vector for m in self.members]).astype(np.float32)

            new_centroid = vectors.mean(axis=0)

            norm = np.linalg.norm(new_centroid)

            if norm > 0:

                self.centroid = (new_centroid / norm).astype(np.float32)

    def remove_member(
        self, exemplar_id: str, exemplar_keywords: Optional[Set[str]] = None
    ):

        self.members = [m for m in self.members if m.id != exemplar_id]

        if exemplar_keywords:

            for k in exemplar_keywords:

                if k in self.keyword_to_member_ids:

                    self.keyword_to_member_ids[k] = [
                        mid
                        for mid in self.keyword_to_member_ids[k]
                        if mid != exemplar_id
                    ]

                    if not self.keyword_to_member_ids[k]:

                        del self.keyword_to_member_ids[k]

                if k in self.keyword_counts:

                    self.keyword_counts[k] -= 1

                    if self.keyword_counts[k] <= 0:

                        del self.keyword_counts[k]

        if self.members:

            vectors = np.stack([m.vector for m in self.members]).astype(np.float32)

            new_centroid = vectors.mean(axis=0)

            norm = np.linalg.norm(new_centroid)

            if norm > 0:

                self.centroid = (new_centroid / norm).astype(np.float32)

    def get_avg_internalization(self) -> float:

        if not self.members:

            return 0.0

        total_i = sum(m.internalization_score for m in self.members)

        return total_i / len(self.members)

    def get_max_distance(self) -> float:

        if not self.members:

            return 1e-6

        max_d = 0.0

        for m in self.members:

            d = np.linalg.norm(m.vector - self.centroid)

            if d > max_d:

                max_d = d

        return max_d if max_d > 1e-9 else 1e-9


class OnlineClusterIndex:

    def __init__(
        self,
        cache: ExemplarCache,
        similarity_threshold: float = 0.97,
        vector_dim: int = 768,
        max_capacity: int = 1000,
        eviction_lambda: float = 0.5,
        kbci: bool = True,
        policy: EvictionPolicy = EvictionPolicy.PROPOSED,
        eviction_batch_size: int = 64,
        enable_semantic_path: bool = True,
        enable_keyword_path: bool = True,
    ):

        self.cache = cache

        self.clusters: List[VectorCluster] = []

        self.id_map: Dict[str, Exemplar] = {}

        self.similarity_threshold = similarity_threshold

        self.vector_dim = vector_dim

        self.total_exemplars = 0

        self.max_capacity = max_capacity

        self.eviction_lambda = eviction_lambda

        self.eviction_batch_size = max(1, int(eviction_batch_size))

        self.policy = policy

        self.eviction_total_time_s = 0.0

        self.eviction_total_calls = 0

        self.eviction_total_items = 0

        self.centroids_matrix = np.empty((0, vector_dim), dtype=np.float32)

        self._centroid_count = 0

        self._centroid_capacity = 0

        self._cluster_row_map: Dict[int, int] = {}

        self._matrix_dirty = False

        self.kbci = kbci

        self.enable_semantic_path = bool(enable_semantic_path)

        self.enable_keyword_path = bool(enable_keyword_path)

        self.global_token_counts = Counter()

        self.total_tokens_seen = 0

        self.keyword_bridge: Dict[str, Tuple[int, int]] = {}

        self.stopword_ratio_threshold = 0.00004

        self._index_file_path: Optional[str] = None

        try:

            self.nlp = spacy.load("en_core_web_sm", disable=["ner"])

        except:

            print(
                "[Warning] spaCy model not found. Run 'python -m spacy download en_core_web_sm'"
            )

            self.nlp = None

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:

        dot_product = np.dot(vec_a, vec_b)

        norm_a = np.linalg.norm(vec_a)

        norm_b = np.linalg.norm(vec_b)

        if norm_a == 0 or norm_b == 0:

            return 0.0

        return dot_product / (norm_a * norm_b)

    def set_routing_path_switches(
        self,
        enable_semantic_path: Optional[bool] = None,
        enable_keyword_path: Optional[bool] = None,
    ):

        if enable_semantic_path is not None:

            self.enable_semantic_path = bool(enable_semantic_path)

        if enable_keyword_path is not None:

            self.enable_keyword_path = bool(enable_keyword_path)

        if not self.enable_semantic_path and not self.enable_keyword_path:

            self.enable_semantic_path = True

            print(
                "[Index] Warning: both routing paths disabled. Fallback to semantic path."
            )

    def calculate_query_internalization(
        self,
        query_vector: np.ndarray,
        query_text: str = None,
        enable_semantic_path: Optional[bool] = None,
        enable_keyword_path: Optional[bool] = None,
    ) -> Tuple[float, List[Tuple[VectorCluster, float]]]:

        if isinstance(query_vector, list):

            query_vector = np.array(query_vector)

        norm = np.linalg.norm(query_vector)

        q_vec = query_vector / norm if norm > 1e-9 else query_vector

        use_semantic_path = (
            self.enable_semantic_path
            if enable_semantic_path is None
            else bool(enable_semantic_path)
        )

        use_keyword_path = (
            self.enable_keyword_path
            if enable_keyword_path is None
            else bool(enable_keyword_path)
        )

        collected_i_scores = []

        selected_clusters_map = {}

        if use_semantic_path:

            vec_candidates = self.search_adaptive_clusters(q_vec, min_samples=1)

            if vec_candidates:

                best_c, c_sim = vec_candidates[0]

                selected_clusters_map[best_c.cluster_id] = (best_c, c_sim)

                best_m_sim = -1.0

                best_m_i = 0.0

                found_match = False

                for m in best_c.members:

                    m_sim = np.dot(q_vec, m.vector)

                    if m_sim > best_m_sim:

                        best_m_sim = m_sim

                        best_m_i = m.internalization_score

                        found_match = True

                if found_match:

                    collected_i_scores.append(best_m_i)

        if use_keyword_path and self.kbci and query_text:

            keywords = self._tokenize_and_filter(query_text)

            for k in keywords:

                if k in self.keyword_bridge:

                    cid, _ = self.keyword_bridge[k]

                    if 0 <= cid < len(self.clusters):

                        bridge_c = self.clusters[cid]

                        if cid not in selected_clusters_map:

                            c_sim = np.dot(q_vec, bridge_c.centroid)

                            selected_clusters_map[cid] = (bridge_c, c_sim)

                        target_ids = bridge_c.keyword_to_member_ids.get(k, [])

                        if target_ids:

                            best_k_sim = -1.0

                            best_k_i = 0.0

                            found_k_match = False

                            for eid in target_ids:

                                m = self.get_exemplar(eid)

                                if m:

                                    k_sim = np.dot(q_vec, m.vector)

                                    if k_sim > best_k_sim:

                                        best_k_sim = k_sim

                                        best_k_i = m.internalization_score

                                        found_k_match = True

                            if found_k_match:

                                collected_i_scores.append(best_k_i)

        if not collected_i_scores:

            avg_i = 0.0

        else:

            avg_i = sum(collected_i_scores) / len(collected_i_scores)

        return avg_i, list(selected_clusters_map.values())

    def _extract_query_keywords_for_bm25(self, query_text: str) -> Set[str]:

        if not query_text:

            return set()

        keywords = self._tokenize_and_filter(query_text, update_stats=False)

        if keywords:

            return keywords

        raw_words = re.findall(r"\b[a-zA-Z0-9]+\b", str(query_text).lower())

        return {w for w in raw_words if len(w) > 2}

    def search_bm25_exemplars(
        self, query_text: str, top_n: int = 64, k1: float = 1.2, b: float = 0.75
    ) -> List[Tuple[Exemplar, float]]:

        if not query_text or not self.id_map:

            return []

        query_keywords = self._extract_query_keywords_for_bm25(query_text)

        if not query_keywords:

            return []

        keyword_postings: Dict[str, Set[str]] = {}

        candidate_ids: Set[str] = set()

        for kw in query_keywords:

            posting_ids: Set[str] = set()

            for cluster in self.clusters:

                member_ids = cluster.keyword_to_member_ids.get(kw)

                if member_ids:

                    posting_ids.update(member_ids)

            if posting_ids:

                keyword_postings[kw] = posting_ids

                candidate_ids.update(posting_ids)

        if not candidate_ids:

            return []

        candidate_exemplars: Dict[str, Exemplar] = {}

        total_doc_len = 0.0

        for eid in candidate_ids:

            ex = self.get_exemplar(eid)

            if ex is None:

                continue

            candidate_exemplars[eid] = ex

            total_doc_len += max(1, len(ex.keywords))

        if not candidate_exemplars:

            return []

        avg_doc_len = total_doc_len / max(len(candidate_exemplars), 1)

        total_docs = max(len(self.id_map), 1)

        scored: List[Tuple[Exemplar, float]] = []

        for ex in candidate_exemplars.values():

            doc_keywords = ex.keywords or set()

            doc_len = max(1, len(doc_keywords))

            norm = 1.0 - b + b * (doc_len / max(avg_doc_len, 1e-9))

            score = 0.0

            for kw, posting_ids in keyword_postings.items():

                if kw not in doc_keywords:

                    continue

                df = len(posting_ids)

                if df <= 0:

                    continue

                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))

                tf = 1.0

                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * norm)

            if score > 0.0:

                scored.append((ex, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)

        top_n = max(1, int(top_n))

        return scored[:top_n]

    def _generate_ngrams(self, tokens: List[str], n: int) -> List[str]:

        if len(tokens) < n:

            return []

        return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    def _tokenize_and_filter(self, text: str, update_stats: bool = False) -> Set[str]:

        raw_words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

        candidates = []

        candidates.extend(raw_words)

        candidates.extend(self._generate_ngrams(raw_words, 2))

        if update_stats:

            self.total_tokens_seen += len(candidates)

            self.global_token_counts.update(candidates)

        valid_keywords = set()

        for t in candidates:

            count = self.global_token_counts.get(t, 0)

            ratio = count / self.total_tokens_seen

            if ratio <= self.stopword_ratio_threshold:

                if len(t) > 2:

                    valid_keywords.add(t)

        return valid_keywords

    def insert(
        self,
        vector: np.ndarray,
        content: str,
        initial_loss: float = None,
        initial_i: float = None,
    ) -> Tuple[str, List[str]]:

        if isinstance(vector, list):

            vector = np.array(vector)

        norm = np.linalg.norm(vector)

        if norm > 0:

            vector = vector / norm

        eid = str(uuid.uuid4())

        self.cache.put(eid, content)

        exemplar = Exemplar(vector, eid)

        q_text = content.split("\n")[0]

        keywords = self._tokenize_and_filter(q_text, update_stats=True)

        exemplar.keywords = keywords

        exemplar.content_length = len(content)

        exemplar.last_accessed = time.time()

        if initial_i is not None:

            exemplar.internalization_score = max(0.0, min(1.0, initial_i))

        elif initial_loss is not None:

            exemplar.internalization_score = ColdStartUtil.calculate_internalization(
                initial_loss
            )

        else:

            exemplar.internalization_score = 0.0

        self.id_map[eid] = exemplar

        best_cluster = None

        max_sim = -1.0

        created_new_cluster = False

        if self.clusters:

            if self._matrix_dirty or len(self.clusters) != self._centroid_count:

                self._refresh_matrix()

            sims = np.dot(self.centroids_matrix[: self._centroid_count], vector)

            best_idx = int(np.argmax(sims))

            max_sim = float(sims[best_idx])

            best_cluster = self.clusters[best_idx]

        if best_cluster is not None and max_sim >= self.similarity_threshold:

            distance = 1.0 - max_sim

            best_cluster.add_member(exemplar, distance)

            target_cluster = best_cluster

        else:

            new_id = len(self.clusters)

            new_cluster = VectorCluster(new_id, vector)

            new_cluster.add_member(exemplar, distance=0.0)

            self.clusters.append(new_cluster)

            target_cluster = new_cluster

            created_new_cluster = True

        self.total_exemplars += 1

        if created_new_cluster:

            if not self._append_centroid_row(target_cluster):

                self._matrix_dirty = True

        else:

            if not self._update_centroid_row(target_cluster):

                self._matrix_dirty = True

        if keywords:

            cid = target_cluster.cluster_id

            for k in keywords:

                target_cluster.keyword_counts[k] += 1

                new_cluster_count = target_cluster.keyword_counts[k]

                if k not in self.keyword_bridge:

                    self.keyword_bridge[k] = (cid, new_cluster_count)

                else:

                    champion_cid, max_count = self.keyword_bridge[k]

                    if cid == champion_cid:

                        self.keyword_bridge[k] = (cid, new_cluster_count)

                    elif new_cluster_count > max_count:

                        self.keyword_bridge[k] = (cid, new_cluster_count)

        evicted_ids = []

        if self.total_exemplars > self.max_capacity:

            overflow = self.total_exemplars - self.max_capacity

            batch_size = max(1, int(getattr(self, "eviction_batch_size", 64)))

            num_to_evict = max(overflow, batch_size)

            evicted_ids = self._evict_exemplars(num_to_evict=num_to_evict)

        return eid, evicted_ids

    def get_exemplar(self, eid: str) -> Optional[Exemplar]:

        return self.id_map.get(eid)

    def _repair_keyword_bridge(self, affected_keywords: Set[str]):

        if not affected_keywords:

            return

        best_counts = {k: 0 for k in affected_keywords}

        best_cids = {k: None for k in affected_keywords}

        for cluster in self.clusters:

            if len(affected_keywords) < len(cluster.keyword_counts):

                for k in affected_keywords:

                    count = cluster.keyword_counts.get(k, 0)

                    if count > best_counts[k]:

                        best_counts[k] = count

                        best_cids[k] = cluster.cluster_id

            else:

                for k, count in cluster.keyword_counts.items():

                    if k in affected_keywords:

                        if count > best_counts[k]:

                            best_counts[k] = count

                            best_cids[k] = cluster.cluster_id

        for k in affected_keywords:

            cid = best_cids[k]

            count = best_counts[k]

            if cid is None or count <= 0:

                self.keyword_bridge.pop(k, None)

            else:

                self.keyword_bridge[k] = (cid, count)

    def _update_centroid_row(self, target_cluster: VectorCluster) -> bool:

        if self._matrix_dirty or self._centroid_count != len(self.clusters):

            return False

        row_idx = self._cluster_row_map.get(target_cluster.cluster_id)

        if row_idx is None or row_idx >= self._centroid_count:

            return False

        self.centroids_matrix[row_idx] = target_cluster.centroid.astype(np.float32)

        return True

    def _ensure_centroid_capacity(
        self, required_rows: int, expected_dim: Optional[int] = None
    ):

        if required_rows <= self._centroid_capacity:

            return

        if expected_dim is not None and int(expected_dim) > 0:

            active_dim = int(expected_dim)

        else:

            active_dim = int(self.vector_dim)

        if (
            self._centroid_count > 0
            and self.centroids_matrix.ndim == 2
            and self.centroids_matrix.shape[1] > 0
        ):

            active_dim = int(self.centroids_matrix.shape[1])

        self.vector_dim = active_dim

        new_capacity = max(8, self._centroid_capacity)

        while new_capacity < required_rows:

            new_capacity *= 2

        new_matrix = np.empty((new_capacity, active_dim), dtype=np.float32)

        if self._centroid_count > 0:

            new_matrix[: self._centroid_count] = self.centroids_matrix[
                : self._centroid_count
            ]

        self.centroids_matrix = new_matrix

        self._centroid_capacity = new_capacity

    def _append_centroid_row(self, new_cluster: VectorCluster) -> bool:

        if self._matrix_dirty:

            return False

        if self._centroid_count != len(self.clusters) - 1:

            return False

        if self._centroid_count == 0 and self._centroid_capacity == 0:

            self.vector_dim = int(new_cluster.centroid.shape[0])

        self._ensure_centroid_capacity(
            self._centroid_count + 1,
            expected_dim=int(new_cluster.centroid.shape[0]),
        )

        self.centroids_matrix[self._centroid_count] = new_cluster.centroid.astype(
            np.float32
        )

        self._cluster_row_map[new_cluster.cluster_id] = self._centroid_count

        self._centroid_count += 1

        return True

    def _compact_empty_clusters_and_matrix(self) -> bool:

        empty_indices = [
            idx
            for idx, cluster in enumerate(self.clusters)
            if len(cluster.members) == 0
        ]

        if not empty_indices:

            return True

        self.clusters = [
            cluster for cluster in self.clusters if len(cluster.members) > 0
        ]

        return False

    def _evict_exemplars(self, num_to_evict: int = 1) -> List[str]:

        if num_to_evict <= 0 or self.total_exemplars <= 0:

            return []

        eviction_start_ts = time.perf_counter()

        self.eviction_total_calls += 1

        candidates = []

        for cluster in self.clusters:

            d_max = cluster.get_max_distance()

            if d_max < 1e-6:

                d_max_sq = 1.0

            else:

                d_max_sq = d_max**2

            for member in cluster.members:

                score = 0.0

                if self.policy == EvictionPolicy.LRU:

                    score = member.last_accessed

                elif self.policy == EvictionPolicy.DIVERSITY:

                    diff = member.vector - cluster.centroid

                    dist = np.linalg.norm(diff)

                    score = dist

                elif self.policy == EvictionPolicy.IC_CACHE:

                    length = max(1, member.content_length)

                    score = member.success_count / length

                else:

                    diff = member.vector - cluster.centroid

                    d_sq = np.dot(diff, diff)

                    knowledge_utility = 1.0 - member.internalization_score

                    volume_proxy = d_sq / d_max_sq

                    score = knowledge_utility + self.eviction_lambda * volume_proxy

                candidates.append((score, cluster, member.id))

        victims = heapq.nsmallest(num_to_evict, candidates, key=lambda x: x[0])

        removed_ids = []

        affected_keywords = set()

        from collections import defaultdict

        evictions_by_cluster = defaultdict(list)

        for score, cluster, eid in victims:

            content = self.cache.get(eid)

            removed_ids.append((eid, content))

            exemplar_obj = self.id_map.get(eid)

            exemplar_keywords = (
                set(exemplar_obj.keywords) if exemplar_obj is not None else set()
            )

            affected_keywords.update(exemplar_keywords)

            evictions_by_cluster[cluster.cluster_id].append((eid, exemplar_keywords))

            self.cache.delete(eid)

            if eid in self.id_map:

                del self.id_map[eid]

            self.total_exemplars -= 1

        affected_clusters = []

        cluster_map = {c.cluster_id: c for c in self.clusters}

        for cid, evictions in evictions_by_cluster.items():

            cluster = cluster_map[cid]

            cluster.remove_members_batch(evictions)

            affected_clusters.append(cluster)

        matrix_ok = True

        for cluster in affected_clusters:

            if len(cluster.members) > 0:

                matrix_ok = self._update_centroid_row(cluster) and matrix_ok

        matrix_ok = self._compact_empty_clusters_and_matrix() and matrix_ok

        if not matrix_ok:

            self._matrix_dirty = True

        if affected_keywords:

            self._repair_keyword_bridge(affected_keywords)

        eviction_elapsed_s = time.perf_counter() - eviction_start_ts

        self.eviction_total_time_s += eviction_elapsed_s

        self.eviction_total_items += len(removed_ids)

        return removed_ids

    def get_eviction_timing_stats(self) -> Dict[str, float]:

        total_time = float(getattr(self, "eviction_total_time_s", 0.0) or 0.0)

        total_calls = int(getattr(self, "eviction_total_calls", 0) or 0)

        total_items = int(getattr(self, "eviction_total_items", 0) or 0)

        avg_per_item = total_time / max(total_items, 1)

        avg_per_call = total_time / max(total_calls, 1)

        return {
            "total_time_s": total_time,
            "total_calls": total_calls,
            "total_items": total_items,
            "avg_time_per_item_s": avg_per_item,
            "avg_time_per_call_s": avg_per_call,
        }

    def _refresh_matrix(self):

        if not self.clusters:

            self.centroids_matrix = np.empty((0, self.vector_dim), dtype=np.float32)

            self._centroid_count = 0

            self._centroid_capacity = 0

            self._cluster_row_map = {}

        else:

            centroids = [c.centroid for c in self.clusters]

            mat = np.stack(centroids).astype(np.float32)

            self.vector_dim = int(mat.shape[1])

            self.centroids_matrix = mat

            self._centroid_count = mat.shape[0]

            self._centroid_capacity = self._centroid_count

            self._cluster_row_map = {
                c.cluster_id: idx for idx, c in enumerate(self.clusters)
            }

        self._matrix_dirty = False

    def search_adaptive_clusters(
        self, vector: np.ndarray, min_samples: int = 5
    ) -> List[Tuple[VectorCluster, float]]:

        if not self.clusters:

            return []

        if isinstance(vector, list):

            vector = np.array(vector)

        norm = np.linalg.norm(vector)

        if norm > 0:

            vector = vector / norm

        if self._matrix_dirty or len(self.clusters) != self._centroid_count:

            self._refresh_matrix()

        sims = np.dot(self.centroids_matrix[: self._centroid_count], vector)

        if min_samples <= 1:

            best_idx = int(np.argmax(sims))

            return [(self.clusters[best_idx], float(sims[best_idx]))]

        sorted_indices = np.argsort(sims)[::-1]

        selected_clusters = []

        current_count = 0

        for idx in sorted_indices:

            cluster = self.clusters[idx]

            sim = float(sims[idx])

            selected_clusters.append((cluster, sim))

            current_count += len(cluster.members)

            if current_count >= min_samples:

                break

        return selected_clusters

    def build_from_dataset_fast(
        self,
        data_source: List[Tuple[str, str]],
        model,
        tokenizer,
        device,
        batch_size: int = 32,
    ):

        print(f"Starting Fast Build for {len(data_source)} samples...")

        original_padding_side = tokenizer.padding_side

        tokenizer.padding_side = "right"

        if tokenizer.pad_token is None:

            tokenizer.pad_token = tokenizer.eos_token

        all_questions = [r[0] for r in data_source]

        all_answers = [r[1] for r in data_source]

        all_vectors = []

        for i in tqdm(
            range(0, len(all_questions), batch_size), desc="Computing Embeddings"
        ):

            batch_q = all_questions[i : i + batch_size]

            batch_vecs = get_embedding_batch(batch_q, tokenizer, model, device)

            all_vectors.extend(batch_vecs)

        all_losses = [None] * len(data_source)

        for i in tqdm(range(0, len(data_source), batch_size), desc="Computing Losses"):

            batch_q = all_questions[i : i + batch_size]

            batch_a = all_answers[i : i + batch_size]

            batch_losses = calculate_loss_batch(
                model, tokenizer, batch_q, batch_a, device
            )

            all_losses[i : i + len(batch_losses)] = batch_losses

        for i in tqdm(range(len(data_source)), desc="Inserting into Index"):

            self.insert(
                all_vectors[i],
                f"Question: {all_questions[i]}\nAnswer: {all_answers[i]}",
                initial_loss=all_losses[i],
            )

        self._refresh_matrix()

        print(
            f"Fast Build Complete. Total Exemplars: {self.total_exemplars}. Clusters: {len(self.clusters)}"
        )

    def build_from_dataset(
        self,
        dataset_path: str,
        model,
        tokenizer,
        device,
        limit: int = None,
        seed: int = 2024,
    ):

        print(f"Loading dataset from {dataset_path}...")

        if not os.path.exists(dataset_path):

            print(f"Error: Dataset file not found at {dataset_path}")

            return

        rows = []

        with open(dataset_path, "r", encoding="utf-8") as f:

            reader = csv.reader(f, delimiter="\t")

            try:

                header = next(reader)

            except StopIteration:

                print("Error: Empty dataset file.")

                return

            try:

                q_idx = header.index("question")

                a_idx = header.index("possible_answers")

            except ValueError:

                q_idx, a_idx = 4, 5

            for row in reader:

                if len(row) > max(q_idx, a_idx):

                    rows.append((row[q_idx], row[a_idx]))

        print(f"Shuffling dataset with seed {seed}...")

        random.Random(seed).shuffle(rows)

        if limit:

            rows = rows[:limit]

        print(f"Building index for {len(rows)} samples...")

        for question, answer in tqdm(rows, desc="Indexing"):

            embedding = get_embedding(question, tokenizer, model, device)

            try:

                if answer.startswith("[") and answer.endswith("]"):

                    import ast

                    ans_list = ast.literal_eval(answer)

                    final_ans = ans_list[0] if ans_list else answer

                else:

                    final_ans = answer

            except:

                final_ans = answer

            content = f"Question: {question}\nAnswer: {final_ans}"

            sample_loss = calculate_sample_loss(
                model, tokenizer, question, final_ans, device
            )

            self.insert(embedding, content, initial_loss=sample_loss)

        print(
            f"Index build complete. Total exemplars: {self.total_exemplars}, Clusters: {len(self.clusters)}"
        )

    def save_to_disk(self, file_path: str):

        print(f"[Index] Saving index to {file_path}...")

        self._index_file_path = file_path

        self.centroids_matrix = np.empty((0, self.vector_dim), dtype=np.float32)

        self.cluster_id_list = []

        self._matrix_dirty = True

        try:

            os.makedirs(os.path.dirname(file_path), exist_ok=True)

            with open(file_path, "wb") as f:

                pickle.dump(self, f)

            print(
                f"[Index] Saved successfully. Total Exemplars: {self.total_exemplars}"
            )

        except Exception as e:

            print(f"[Index] Save failed: {e}")

    @staticmethod
    def load_from_disk(
        file_path: str,
        similarity_threshold: float = None,
        max_capacity: int = None,
        eviction_lambda: float = None,
        eviction_batch_size: int = None,
        policy: "EvictionPolicy" = None,
        kbci: bool = None,
        stopword_ratio_threshold: float = None,
        auto_rebuild: bool = True,
    ):

        print(f"[Index] Loading index from {file_path}...")

        if not os.path.exists(file_path):

            raise FileNotFoundError(f"Index file not found: {file_path}")

        try:

            with open(file_path, "rb") as f:

                index_obj = pickle.load(f)

            index_obj._index_file_path = file_path

            import spacy

            try:

                index_obj.nlp = spacy.load("en_core_web_sm", disable=["ner"])

                print("  [Patch] spaCy model loaded.")

            except:

                index_obj.nlp = None

            from collections import defaultdict, Counter

            print(f"  [Patch] Verifying {len(index_obj.clusters)} clusters...")

            for c in index_obj.clusters:

                if not hasattr(c, "keyword_to_member_ids"):

                    c.keyword_to_member_ids = defaultdict(list)

                if not hasattr(c, "keyword_counts"):

                    c.keyword_counts = Counter()

            if not hasattr(index_obj, "global_token_counts"):

                index_obj.global_token_counts = Counter()

            if not hasattr(index_obj, "total_tokens_seen"):

                index_obj.total_tokens_seen = 0

            if not hasattr(index_obj, "keyword_bridge"):

                index_obj.keyword_bridge = {}

            if not hasattr(index_obj, "stopword_ratio_threshold"):

                index_obj.stopword_ratio_threshold = 0.01

            if not hasattr(index_obj, "eviction_batch_size"):

                index_obj.eviction_batch_size = 64

            if not hasattr(index_obj, "_centroid_count"):

                index_obj._centroid_count = 0

            if not hasattr(index_obj, "_centroid_capacity"):

                index_obj._centroid_capacity = 0

            if not hasattr(index_obj, "_cluster_row_map"):

                index_obj._cluster_row_map = {}

            if not hasattr(index_obj, "enable_semantic_path"):

                index_obj.enable_semantic_path = True

            if not hasattr(index_obj, "enable_keyword_path"):

                index_obj.enable_keyword_path = True

            if not hasattr(index_obj, "eviction_total_time_s"):

                index_obj.eviction_total_time_s = 0.0

            if not hasattr(index_obj, "eviction_total_calls"):

                index_obj.eviction_total_calls = 0

            if not hasattr(index_obj, "eviction_total_items"):

                index_obj.eviction_total_items = 0

            inferred_dim = None

            if getattr(index_obj, "clusters", None):

                for c in index_obj.clusters:

                    if getattr(c, "centroid", None) is not None:

                        inferred_dim = int(c.centroid.shape[0])

                        break

            if (
                inferred_dim is None
                and getattr(index_obj, "centroids_matrix", None) is not None
            ):

                if (
                    index_obj.centroids_matrix.ndim == 2
                    and index_obj.centroids_matrix.shape[1] > 0
                ):

                    inferred_dim = int(index_obj.centroids_matrix.shape[1])

            if inferred_dim is not None and inferred_dim > 0:

                index_obj.vector_dim = inferred_dim

            if True:

                recalibrate_i_power = 1.8

                print(
                    f"  [Patch] Recalibrating Internalization Scores (Power={recalibrate_i_power})..."
                )

                for eid, ex in index_obj.id_map.items():

                    ex.internalization_score = (
                        ex.internalization_score**recalibrate_i_power
                    )

            index_obj.kbci = (
                kbci if kbci is not None else getattr(index_obj, "kbci", False)
            )

            kbci_dirty = False

            if stopword_ratio_threshold is not None:

                old_sw_thresh = getattr(index_obj, "stopword_ratio_threshold", 0.01)

                if abs(old_sw_thresh - stopword_ratio_threshold) > 1e-6:

                    print(
                        f"  [Config] Stopword Threshold changed: {old_sw_thresh} -> {stopword_ratio_threshold}"
                    )

                    index_obj.stopword_ratio_threshold = stopword_ratio_threshold

                    kbci_dirty = True

            need_rebuild_clusters = False

            if similarity_threshold is not None:

                if abs(index_obj.similarity_threshold - similarity_threshold) > 1e-6:

                    print(
                        f"  [Config] Cluster Threshold changed: {index_obj.similarity_threshold} -> {similarity_threshold}"
                    )

                    index_obj.similarity_threshold = similarity_threshold

                    need_rebuild_clusters = True

            if max_capacity is not None:

                index_obj.max_capacity = max_capacity

            if eviction_lambda is not None:

                index_obj.eviction_lambda = eviction_lambda

            if eviction_batch_size is not None:

                index_obj.eviction_batch_size = max(1, int(eviction_batch_size))

            if policy is not None:

                index_obj.policy = policy

            if auto_rebuild:

                if need_rebuild_clusters:

                    print(
                        "  [Action] Similarity threshold changed. Triggering full rebuild..."
                    )

                    index_obj.rebuild(
                        new_threshold=similarity_threshold,
                        persist_file_path=file_path,
                        refresh_kbci=True,
                        auto_persist=True,
                    )

                elif kbci_dirty:

                    print(
                        "  [Action] Stopword threshold changed. Rebuilding KBCI structures..."
                    )

                    index_obj.rebuild_kbci()

                else:

                    print(
                        "  [Action] Applying fast KBCI refresh to ensure logic consistency..."
                    )

                    index_obj.rebuild_kbci()

            index_obj._refresh_matrix()

            return index_obj

        except Exception as e:

            import traceback

            print(f"[Index] Load failed: {e}")

            traceback.print_exc()

            return None

    def rebuild(
        self,
        new_threshold: float = None,
        persist_file_path: Optional[str] = None,
        refresh_kbci: bool = False,
        auto_persist: bool = True,
    ):

        threshold_changed = False

        if new_threshold is not None:

            if abs(self.similarity_threshold - new_threshold) > 1e-6:

                threshold_changed = True

            self.similarity_threshold = new_threshold

        print(f"[Index] Rebuilding index with threshold {self.similarity_threshold}...")

        all_exemplars = list(self.id_map.values())

        self.clusters = []

        self.id_map = {}

        self.total_exemplars = 0

        self.centroids_matrix = np.empty((0, self.vector_dim), dtype=np.float32)

        self._matrix_dirty = True

        for ex in tqdm(all_exemplars, desc="Rebuilding Clusters"):

            self._insert_existing(ex)

        print(f"[Index] Rebuild complete. Clusters: {len(self.clusters)}")

        if refresh_kbci:

            self.rebuild_kbci()

        if auto_persist and new_threshold is not None:

            target_path = persist_file_path or getattr(self, "_index_file_path", None)

            if target_path:

                self.save_to_disk(target_path)

                print(f"[Index] Rebuilt index persisted to {target_path}")

            else:

                print(
                    "[Index] Rebuild finished, but no persistence path found. Skip saving."
                )

    def rebuild_kbci(self, new_threshold: float = None):

        if new_threshold is not None:

            self.stopword_ratio_threshold = new_threshold

        print(
            f"[Index] Rebuilding KBCI structures (Threshold={self.stopword_ratio_threshold})..."
        )

        self.global_token_counts.clear()

        self.total_tokens_seen = 0

        self.keyword_bridge.clear()

        for c in self.clusters:

            c.keyword_counts.clear()

            c.keyword_to_member_ids.clear()

        all_contents = list(self.cache._store.values())

        for content in tqdm(all_contents, desc="KBCI Pass 1 (Global Stats)"):

            q_text = content.split("\n")[0]

            self._tokenize_and_filter(q_text, update_stats=True)

        print(f"  - Pass 2: Updating Mapping...")

        for cluster in tqdm(self.clusters, desc="KBCI Pass 2"):

            cid = cluster.cluster_id

            for member in cluster.members:

                content = self.cache.get(member.id)

                if not content:

                    continue

                q_text = content.split("\n")[0]

                valid_keywords = self._tokenize_and_filter(q_text, update_stats=False)

                member.keywords = valid_keywords

                for k in valid_keywords:

                    cluster.keyword_counts[k] += 1

                    cluster.keyword_to_member_ids[k].append(member.id)

                    new_count = cluster.keyword_counts[k]

                    if k not in self.keyword_bridge:

                        self.keyword_bridge[k] = (cid, new_count)

                    else:

                        _, max_count = self.keyword_bridge[k]

                        if new_count > max_count:

                            self.keyword_bridge[k] = (cid, new_count)

        print(f"[Index] KBCI Rebuild Complete. Bridge Keys: {len(self.keyword_bridge)}")

    def _insert_existing(self, exemplar: Exemplar):

        self.id_map[exemplar.id] = exemplar

        best_cluster = None

        max_sim = -1.0

        for cluster in self.clusters:

            sim = self._cosine_similarity(exemplar.vector, cluster.centroid)

            if sim > max_sim:

                max_sim = sim

                best_cluster = cluster

        if best_cluster is not None and max_sim >= self.similarity_threshold:

            distance = 1.0 - max_sim

            best_cluster.add_member(exemplar, distance)

        else:

            new_id = len(self.clusters)

            new_cluster = VectorCluster(new_id, exemplar.vector)

            new_cluster.add_member(exemplar, distance=0.0)

            self.clusters.append(new_cluster)

        self.total_exemplars += 1

        self._matrix_dirty = True

    def export_cluster_structure(self, file_path: str):

        print(f"Exporting cluster structure to {file_path}...")

        try:

            with open(file_path, "w", encoding="utf-8") as f:

                f.write(f"=== Vector Index Structure ===\n")

                f.write(f"Total Clusters: {len(self.clusters)}\n")

                f.write(f"Total Exemplars: {self.total_exemplars}\n")

                f.write(f"Dim: {self.vector_dim}\n")

                f.write("=" * 40 + "\n\n")

                sorted_clusters = sorted(
                    self.clusters, key=lambda c: len(c.members), reverse=True
                )

                for i, cluster in enumerate(sorted_clusters):

                    f.write(
                        f"[Cluster ID: {cluster.cluster_id}] Size: {len(cluster.members)}\n"
                    )

                    f.write(
                        f"  Centroid Norm: {np.linalg.norm(cluster.centroid):.4f}\n"
                    )

                    f.write(
                        f"  Avg Internalization: {cluster.get_avg_internalization():.4f}\n"
                    )

                    f.write(f"  Members:\n")

                    sorted_members = sorted(
                        cluster.members, key=lambda m: m.cluster_distance
                    )

                    for m in sorted_members:

                        content = self.cache.get(m.id)

                        if content:

                            display_text = content.replace("\n", " | ")[:80]

                            if len(content) > 80:

                                display_text += "..."

                        else:

                            display_text = "[CONTENT LOST]"

                        f.write(
                            f"    - ID: {m.id[:8]} | I: {m.internalization_score:.2f} | Dist: {m.cluster_distance:.4f} | Text: {display_text}\n"
                        )

                    f.write("\n")

            print("Export successful.")

        except Exception as e:

            print(f"Export failed: {e}")


def calculate_sample_loss(model, tokenizer, question, answer, device):

    prompt = f"Question: {question}\nAnswer:"

    full_text = prompt + " " + answer + tokenizer.eos_token

    inputs = tokenizer(
        full_text, return_tensors="pt", truncation=True, max_length=1024
    ).to(device)

    input_ids = inputs.input_ids

    prompt_ids = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)

    prompt_len = prompt_ids.shape[1]

    labels = input_ids.clone()

    if prompt_len < labels.shape[1]:

        labels[:, :prompt_len] = -100

    else:

        labels[:] = -100

    with torch.no_grad():

        outputs = model(input_ids=input_ids, labels=labels)

    return outputs.loss.item()


def get_embedding_batch(texts: List[str], tokenizer, model, device) -> List[np.ndarray]:

    model.eval()

    inputs = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=1024
    ).to(device)

    with torch.no_grad():

        outputs = model(**inputs, output_hidden_states=True)

        last_hidden_state = outputs.hidden_states[-1]

        attention_mask = inputs["attention_mask"]

        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )

        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)

        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        mean_embeddings = sum_embeddings / sum_mask

    return mean_embeddings.cpu().numpy()


def calculate_loss_batch(
    model, tokenizer, questions: List[str], answers: List[str], device
) -> List[float]:

    prompts = [f"Question: {q}\nAnswer:" for q in questions]

    full_texts = [p + " " + a + tokenizer.eos_token for p, a in zip(prompts, answers)]

    inputs = tokenizer(
        full_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024
    ).to(device)

    input_ids = inputs.input_ids

    labels = input_ids.clone()

    prompt_encs = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False
    )

    prompt_lens = prompt_encs.attention_mask.sum(dim=1)

    for i, p_len in enumerate(prompt_lens):

        labels[i, :p_len] = -100

    labels[inputs["attention_mask"] == 0] = -100

    with torch.no_grad():

        outputs = model(input_ids=input_ids, labels=labels)

        logits = outputs.logits[..., :-1, :].contiguous()

        shift_labels = labels[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

        loss_matrix = loss_fct(logits.view(-1, logits.size(-1)), shift_labels.view(-1))

        loss_matrix = loss_matrix.view(input_ids.shape[0], -1)

        valid_mask = (shift_labels != -100).float()

        sum_loss = (loss_matrix * valid_mask).sum(dim=1)

        num_valid = valid_mask.sum(dim=1)

        sample_losses = torch.where(
            num_valid > 0, sum_loss / num_valid, torch.tensor(0.0).to(device)
        )

    return sample_losses.cpu().numpy().tolist()


class ColdStartUtil:

    @staticmethod
    def calculate_internalization(loss: float, lambda_val: float = 8.0) -> float:

        if loss < 0:

            return 1.0

        return np.exp(-loss / lambda_val)


def get_embedding(text, tokenizer, model, device):

    was_training = model.training

    model.eval()

    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True).to(
        device
    )

    with torch.no_grad():

        outputs = model(**inputs, output_hidden_states=True)

        last_hidden_state = outputs.hidden_states[-1]

        attention_mask = inputs["attention_mask"]

        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )

        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)

        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

        mean_embedding = sum_embeddings / sum_mask

        result = mean_embedding.cpu().numpy()[0]

    if was_training:

        model.train()

    return result
