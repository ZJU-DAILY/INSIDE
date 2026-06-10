import numpy as np

import math

import heapq

from enum import Enum

from typing import Dict, List, Tuple, Any, Optional

from index import VectorCluster, ExemplarCache, OnlineClusterIndex


class RetrievalStatus(Enum):

    SUCCESS = "Success"

    INSUFFICIENT = "Insufficient Exemplars (Offload to Edge Large)"


class ExemplarRetriever:

    def __init__(
        self, cache: ExemplarCache, min_similarity: float = 0.6, sim_base: float = 0.8
    ):

        self.cache = cache

        self.min_sim = min_similarity

        self.sim_base = sim_base

        self.reward_alpha = 1.0

        self.penalty_beta = 0.7

    def _normalize_query_vector(self, query_vector: np.ndarray) -> np.ndarray:

        if isinstance(query_vector, list):

            query_vector = np.array(query_vector)

        norm = np.linalg.norm(query_vector)

        if norm > 1e-9:

            query_vector = query_vector / norm

        return query_vector

    def _finalize_results(
        self, scored_items: List[Dict[str, Any]], top_k: int
    ) -> Dict[str, Any]:

        if top_k == 0:

            top_k = 1

        top_k_items = heapq.nlargest(top_k, scored_items, key=lambda x: x["score"])

        results = []

        for item in top_k_items:

            member = item["exemplar_obj"]

            content = self.cache.get(member.id)

            results.append(
                {
                    "id": member.id,
                    "content": content,
                    "score": float(item.get("score", 0.0)),
                    "sim": float(item.get("sim", 0.0)),
                    "bm25": float(item.get("bm25", 0.0)),
                    "internalization": member.internalization_score,
                }
            )

        status = "Success" if len(results) >= top_k else "Insufficient"

        return {"status": status, "exemplars": results}

    def _minmax_normalize(self, value_map: Dict[str, float]) -> Dict[str, float]:

        if not value_map:

            return {}

        vals = list(value_map.values())

        v_min = min(vals)

        v_max = max(vals)

        if abs(v_max - v_min) < 1e-12:

            return {k: (1.0 if v > 0.0 else 0.0) for k, v in value_map.items()}

        scale = v_max - v_min

        return {k: (v - v_min) / scale for k, v in value_map.items()}

    def _retrieve_default(
        self,
        query_vector: np.ndarray,
        clusters: List[Tuple[Any, float]],
        top_k: int,
        query_text: Optional[str],
        index_obj: Optional[Any],
    ) -> Dict[str, Any]:

        query_vector = self._normalize_query_vector(query_vector)

        query_keywords = set()

        if query_text and index_obj:

            query_keywords = index_obj._tokenize_and_filter(query_text)

        candidates = []

        for cluster, _ in clusters:

            for member in cluster.members:

                raw_sim = np.dot(query_vector, member.vector)

                if raw_sim < 0.4:

                    continue

                overlap = 0

                if query_keywords and member.keywords:

                    overlap = len(query_keywords.intersection(member.keywords))

                match_ratio = 0.0

                if len(query_keywords) > 0:

                    match_ratio = overlap / len(query_keywords)

                reward = self.reward_alpha * match_ratio

                penalty = 0.0

                if len(query_keywords) > 0 and overlap == 0:

                    penalty = self.penalty_beta

                final_score = raw_sim + reward - penalty

                candidates.append(
                    {
                        "exemplar_obj": member,
                        "score": final_score,
                        "sim": raw_sim,
                        "bm25": 0.0,
                        "match_ratio": match_ratio,
                    }
                )

        return self._finalize_results(candidates, top_k)

    def _retrieve_bm25(
        self,
        top_k: int,
        query_text: Optional[str],
        index_obj: Optional[Any],
        route_context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:

        bm25_scores = {}

        if route_context and isinstance(route_context.get("bm25_scores"), dict):

            bm25_scores = {
                str(k): float(v)
                for k, v in route_context.get("bm25_scores", {}).items()
            }

        if (not bm25_scores) and index_obj is not None and query_text:

            if hasattr(index_obj, "search_bm25_exemplars"):

                bm25_ranked = index_obj.search_bm25_exemplars(
                    query_text, top_n=max(top_k, 64)
                )

                bm25_scores = {ex.id: float(score) for ex, score in bm25_ranked}

        candidates = []

        if index_obj is None:

            return self._finalize_results(candidates, top_k)

        for eid, score in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True):

            member = index_obj.get_exemplar(eid)

            if member is None:

                continue

            candidates.append(
                {"exemplar_obj": member, "score": score, "sim": 0.0, "bm25": score}
            )

        return self._finalize_results(candidates, top_k)

    def _retrieve_dense(
        self, query_vector: np.ndarray, clusters: List[Tuple[Any, float]], top_k: int
    ) -> Dict[str, Any]:

        query_vector = self._normalize_query_vector(query_vector)

        candidates = []

        for cluster, _ in clusters:

            for member in cluster.members:

                raw_sim = float(np.dot(query_vector, member.vector))

                candidates.append(
                    {
                        "exemplar_obj": member,
                        "score": raw_sim,
                        "sim": raw_sim,
                        "bm25": 0.0,
                    }
                )

        return self._finalize_results(candidates, top_k)

    def _retrieve_hybrid(
        self,
        query_vector: np.ndarray,
        clusters: List[Tuple[Any, float]],
        top_k: int,
        query_text: Optional[str],
        index_obj: Optional[Any],
        route_context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:

        query_vector = self._normalize_query_vector(query_vector)

        bm25_scores = {}

        dense_weight = 0.7

        if route_context:

            if isinstance(route_context.get("bm25_scores"), dict):

                bm25_scores = {
                    str(k): float(v)
                    for k, v in route_context.get("bm25_scores", {}).items()
                }

            if route_context.get("hybrid_dense_weight") is not None:

                dense_weight = max(
                    0.0, min(1.0, float(route_context.get("hybrid_dense_weight")))
                )

        if (
            (not bm25_scores)
            and index_obj is not None
            and query_text
            and hasattr(index_obj, "search_bm25_exemplars")
        ):

            bm25_ranked = index_obj.search_bm25_exemplars(
                query_text, top_n=max(top_k, 64)
            )

            bm25_scores = {ex.id: float(score) for ex, score in bm25_ranked}

        candidates_map = {}

        for cluster, _ in clusters:

            for member in cluster.members:

                candidates_map[member.id] = member

        if index_obj is not None:

            for eid in bm25_scores.keys():

                member = index_obj.get_exemplar(eid)

                if member is not None:

                    candidates_map[eid] = member

        if not candidates_map:

            return self._finalize_results([], top_k)

        dense_raw = {}

        bm25_raw = {}

        for eid, member in candidates_map.items():

            raw_sim = float(np.dot(query_vector, member.vector))

            dense_raw[eid] = max(raw_sim, 0.0)

            bm25_raw[eid] = float(bm25_scores.get(eid, 0.0))

        dense_norm = self._minmax_normalize(dense_raw)

        bm25_norm = self._minmax_normalize(bm25_raw)

        fused = []

        for eid, member in candidates_map.items():

            d = dense_norm.get(eid, 0.0)

            l = bm25_norm.get(eid, 0.0)

            fused_score = dense_weight * d + (1.0 - dense_weight) * l

            fused.append(
                {
                    "exemplar_obj": member,
                    "score": float(fused_score),
                    "sim": float(dense_raw.get(eid, 0.0)),
                    "bm25": float(bm25_raw.get(eid, 0.0)),
                }
            )

        return self._finalize_results(fused, top_k)

    def _scale_similarity(self, raw_sim: float) -> float:

        if raw_sim <= self.sim_base:

            return 0.001

        return (raw_sim - self.sim_base) / (1.0 - self.sim_base)

    def retrieve(
        self,
        query_vector: np.ndarray,
        clusters: List[Tuple[Any, float]],
        top_k: int = 3,
        query_text: str = None,
        index_obj=None,
        retrieval_profile: str = "default",
        route_context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:

        profile = str(retrieval_profile or "default").strip().lower()

        clusters = clusters or []

        if profile in ("dense", "dense_only", "semantic_only"):

            return self._retrieve_dense(query_vector, clusters, top_k)

        if profile in ("bm25", "lexical", "lexical_only"):

            return self._retrieve_bm25(top_k, query_text, index_obj, route_context)

        if profile in ("hybrid", "naive_hybrid"):

            return self._retrieve_hybrid(
                query_vector, clusters, top_k, query_text, index_obj, route_context
            )

        return self._retrieve_default(
            query_vector, clusters, top_k, query_text, index_obj
        )
