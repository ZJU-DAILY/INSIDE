import numpy as np

from enum import Enum

from typing import Dict, Optional, Any, List, Tuple

from index import OnlineClusterIndex

from retriever import ExemplarRetriever, RetrievalStatus


class RouteDecision(Enum):

    EDGE_DIRECT = "Edge Model (Direct Answer)"

    EDGE_ICL = "Edge Model (Fast Learning)"

    CLOUD_LLM = "Cloud Model (Deep Thinking)"


class QueryRouter:

    def __init__(
        self,
        index: OnlineClusterIndex,
        threshold_direct: float = 0.7,
        threshold_icl: float = 0.3,
        max_k: int = 5,
        use_semantic_path: bool = True,
        use_keyword_path: bool = True,
        retrieval_profile: str = "default",
        bm25_candidate_pool_size: int = 64,
        hybrid_dense_weight: float = 0.7,
        routing_mode: str = "internalization",
        target_offload_rate: float = 0.5,
        ppl_offload_threshold: float = 1.5,
        min_cluster_samples: int = 1,
        retrieval_min_sim: float = 0.6,
        sim_scale_base: float = 0.8,
        **kwargs,
    ):

        self.index = index

        self.th_direct = threshold_direct

        self.th_icl = threshold_icl

        self.max_k = max_k

        self.use_semantic_path = bool(use_semantic_path)

        self.use_keyword_path = bool(use_keyword_path)

        self.retrieval_profile = self._normalize_retrieval_profile(retrieval_profile)

        self.bm25_candidate_pool_size = max(1, int(bm25_candidate_pool_size))

        self.hybrid_dense_weight = max(0.0, min(1.0, float(hybrid_dense_weight)))

        self.min_cluster_samples = max(1, int(min_cluster_samples))

        self.routing_mode = str(routing_mode)

        self.target_offload_rate = float(target_offload_rate)

        self.ppl_offload_threshold = float(ppl_offload_threshold)

        self.sparsity_intercept = float(max_k)

        self.sparsity_slope = -float(max_k)

        self.retriever = ExemplarRetriever(
            cache=index.cache,
            min_similarity=float(retrieval_min_sim),
            sim_base=float(sim_scale_base),
        )

        self.set_routing_path_switches(
            use_semantic_path=self.use_semantic_path,
            use_keyword_path=self.use_keyword_path,
        )

    def _normalize_retrieval_profile(self, profile: Optional[str]) -> str:

        p = str(profile or "default").strip().lower()

        if p in ("default", "dual_path", "semantic_keyword"):

            return "default"

        if p in ("dense", "dense_only", "semantic_only"):

            return "dense"

        if p in ("bm25", "lexical", "lexical_only"):

            return "bm25"

        if p in ("hybrid", "naive_hybrid"):

            return "hybrid"

        print(
            f"[Router] Warning: unknown retrieval_profile={profile}. Fallback to default."
        )

        return "default"

    def set_retrieval_profile(
        self,
        retrieval_profile: Optional[str] = None,
        bm25_candidate_pool_size: Optional[int] = None,
        hybrid_dense_weight: Optional[float] = None,
    ):

        if retrieval_profile is not None:

            self.retrieval_profile = self._normalize_retrieval_profile(
                retrieval_profile
            )

        if bm25_candidate_pool_size is not None:

            self.bm25_candidate_pool_size = max(1, int(bm25_candidate_pool_size))

        if hybrid_dense_weight is not None:

            self.hybrid_dense_weight = max(0.0, min(1.0, float(hybrid_dense_weight)))

    def set_routing_path_switches(
        self,
        use_semantic_path: Optional[bool] = None,
        use_keyword_path: Optional[bool] = None,
    ):

        if use_semantic_path is not None:

            self.use_semantic_path = bool(use_semantic_path)

        if use_keyword_path is not None:

            self.use_keyword_path = bool(use_keyword_path)

        if not self.use_semantic_path and not self.use_keyword_path:

            self.use_semantic_path = True

            print(
                "[Router] Warning: both routing paths disabled. Fallback to semantic path."
            )

        if hasattr(self.index, "set_routing_path_switches"):

            self.index.set_routing_path_switches(
                enable_semantic_path=self.use_semantic_path,
                enable_keyword_path=self.use_keyword_path,
            )

    def update_sparsity_params(self, slope: float, intercept: float):

        self.sparsity_slope = slope

        self.sparsity_intercept = intercept

        print(
            f"[Router] Updated Sparsity Params: K = {slope:.2f} * I + {intercept:.2f}"
        )

    def _avg_internalization(self, exemplars: List[Any]) -> float:

        if not exemplars:

            return 0.0

        vals = []

        for ex in exemplars:

            try:

                vals.append(float(ex.internalization_score))

            except Exception:

                continue

        if not vals:

            return 0.0

        return float(sum(vals) / len(vals))

    def _build_bm25_context(
        self, query_text: Optional[str]
    ) -> Tuple[List[Tuple[Any, float]], Dict[str, float]]:

        if not query_text or not hasattr(self.index, "search_bm25_exemplars"):

            return [], {}

        bm25_ranked = self.index.search_bm25_exemplars(
            query_text, top_n=self.bm25_candidate_pool_size
        )

        bm25_scores = {ex.id: float(score) for ex, score in bm25_ranked}

        return bm25_ranked, bm25_scores

    def _route_bm25_only(
        self, query_text: Optional[str]
    ) -> Tuple[float, List[Tuple[Any, float]], Dict[str, Any], Dict[str, Any]]:

        bm25_ranked, bm25_scores = self._build_bm25_context(query_text)

        bm25_exemplars = [ex for ex, _ in bm25_ranked]

        query_i = self._avg_internalization(bm25_exemplars)

        retrieval_context = {
            "bm25_scores": bm25_scores,
            "hybrid_dense_weight": self.hybrid_dense_weight,
        }

        extra_metrics = {"bm25_candidates": len(bm25_ranked)}

        return query_i, [], retrieval_context, extra_metrics

    def _route_dense_only(
        self, query_vector: np.ndarray
    ) -> Tuple[float, List[Tuple[Any, float]], Dict[str, Any], Dict[str, Any]]:

        semantic_clusters = self.index.search_adaptive_clusters(
            query_vector, min_samples=1
        )

        semantic_top1 = semantic_clusters[:1] if semantic_clusters else []

        if not semantic_top1:

            return 0.0, [], {}, {"dense_cluster_members": 0}

        top_cluster = semantic_top1[0][0]

        query_i = self._avg_internalization(top_cluster.members)

        extra_metrics = {"dense_cluster_members": len(top_cluster.members)}

        return query_i, semantic_top1, {}, extra_metrics

    def _route_hybrid(
        self, query_vector: np.ndarray, query_text: Optional[str]
    ) -> Tuple[float, List[Tuple[Any, float]], Dict[str, Any], Dict[str, Any]]:

        semantic_clusters = self.index.search_adaptive_clusters(
            query_vector, min_samples=1
        )

        semantic_top1 = semantic_clusters[:1] if semantic_clusters else []

        bm25_ranked, bm25_scores = self._build_bm25_context(query_text)

        merged_map = {}

        if semantic_top1:

            for member in semantic_top1[0][0].members:

                merged_map[member.id] = member

        for ex, _ in bm25_ranked:

            merged_map[ex.id] = ex

        query_i = self._avg_internalization(list(merged_map.values()))

        retrieval_context = {
            "bm25_scores": bm25_scores,
            "hybrid_dense_weight": self.hybrid_dense_weight,
        }

        extra_metrics = {
            "bm25_candidates": len(bm25_ranked),
            "hybrid_merged_candidates": len(merged_map),
        }

        return query_i, semantic_top1, retrieval_context, extra_metrics

    def route(self, query_vector: np.ndarray, query_text: str = None) -> Dict:

        retrieval_context: Dict[str, Any] = {}

        extra_metrics: Dict[str, Any] = {}

        if self.retrieval_profile == "dense":

            query_i, candidates, retrieval_context, extra_metrics = (
                self._route_dense_only(query_vector)
            )

        elif self.retrieval_profile == "bm25":

            query_i, candidates, retrieval_context, extra_metrics = (
                self._route_bm25_only(query_text)
            )

        elif self.retrieval_profile == "hybrid":

            query_i, candidates, retrieval_context, extra_metrics = self._route_hybrid(
                query_vector, query_text
            )

        else:

            query_i, candidates = self.index.calculate_query_internalization(
                query_vector,
                query_text,
                enable_semantic_path=self.use_semantic_path,
                enable_keyword_path=self.use_keyword_path,
            )

        dynamic_k = int(self.sparsity_slope * query_i + self.sparsity_intercept)

        dynamic_k = max(0, min(dynamic_k, self.max_k))

        if query_i >= self.th_direct:

            decision = RouteDecision.EDGE_DIRECT

        elif query_i >= self.th_icl:

            decision = RouteDecision.EDGE_ICL

        else:

            decision = RouteDecision.CLOUD_LLM

        return {
            "decision": decision,
            "selected_clusters": candidates,
            "retrieval_profile": self.retrieval_profile,
            "retrieval_context": retrieval_context,
            "metrics": {
                "I_query": query_i,
                "clusters_found": len(candidates),
                "retrieval_profile": self.retrieval_profile,
                "path_switches": {
                    "semantic": self.use_semantic_path,
                    "keyword": self.use_keyword_path,
                },
                **extra_metrics,
            },
            "dynamic_k": dynamic_k,
        }
