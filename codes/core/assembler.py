from typing import List, Dict, Any, Tuple

from index import ExemplarCache


class QueryAssembler:

    def __init__(
        self,
        instruction: str = (
            "You are a helpful assistant. "
            "Answer the question refer to the Reference Examples below. "
            "If the examples are irrelevant to the current question, IGNORE them completely and answer based on your own internal knowledge. "
            "Strictly output ONLY the answer text. "
        ),
        max_context_length: int = 2048,
        sql_prompt_generator: Any = None,
        sql_instruction: str = (
            "Generate a correct SQL query for the given question based on the provided schema and the Reference Examples below. "
            "If the examples are irrelevant to the current question, IGNORE them completely and answer based on your own internal knowledge. "
            "Return SQL only."
        ),
    ):

        self.instruction = instruction

        self.max_len = max_context_length

        self.sql_prompt_generator = sql_prompt_generator

        self.sql_instruction = sql_instruction

    def _extract_db_id(self, query_meta: Dict[str, Any] = None) -> str:

        if not query_meta:

            return ""

        db_id = query_meta.get("db_id")

        return str(db_id).strip() if db_id is not None else ""

    def _format_sql_examples(
        self, exemplars: List[Dict[str, Any]]
    ) -> Tuple[str, List[Dict[str, Any]]]:

        if not exemplars:

            return "None", []

        parts = []

        metadata = []

        cursor = 0

        for i, item in enumerate(exemplars, start=1):

            body = str(item.get("content", "")).strip()

            block = f"Example {i}:\n{body}"

            parts.append(block)

            start = cursor

            end = start + len(block)

            metadata.append({"id": item.get("id"), "char_span": (start, end)})

            cursor = end + 1

        return "\n".join(parts), metadata

    def _assemble_sql(
        self, query: str, exemplars: List[Dict[str, Any]], db_id: str
    ) -> Tuple[str, List[Dict]]:

        u_shaped_exemplars = self._get_u_shaped_order(exemplars)

        examples_text, local_meta = self._format_sql_examples(u_shaped_exemplars)

        prompt = self.sql_prompt_generator.build_prompt(
            question=query,
            db_id=db_id,
            examples_text=examples_text,
            instruction=self.sql_instruction,
        )

        if local_meta and examples_text != "None":

            prefix = prompt.split(f"Example: {examples_text}", 1)[0]

            global_start = len(prefix) + len("Example: ")

            for m in local_meta:

                st, ed = m["char_span"]

                m["char_span"] = (global_start + st, global_start + ed)

        return prompt, local_meta

    def format_exemplar(self, content: str, index: int) -> str:

        return f"--- Example {index} ---\n{content.strip()}"

    def _get_u_shaped_order(self, sorted_items: List[Any]) -> List[Any]:

        return sorted_items[0::2] + sorted_items[1::2][::-1]

    def assemble(
        self,
        query: str,
        retrieved_results: List[Dict[str, Any]],
        query_meta: Dict[str, Any] = None,
    ) -> Tuple[str, List[Dict]]:

        exemplars = retrieved_results

        db_id = self._extract_db_id(query_meta)

        if db_id and self.sql_prompt_generator:

            return self._assemble_sql(query, exemplars, db_id)

        k = len(exemplars)

        prompt_parts = []

        exemplar_metadata = []

        prompt_parts.append(f"System: {self.instruction}\n")

        prompt_parts.append("Reference Examples:")

        u_shaped_exemplars = self._get_u_shaped_order(retrieved_results)

        current_len = sum(len(p) + 1 for p in prompt_parts)

        for i, item in enumerate(u_shaped_exemplars):

            text = self.format_exemplar(item["content"], i + 1)

            start = current_len

            end = start + len(text)

            exemplar_metadata.append({"id": item["id"], "char_span": (start, end)})

            prompt_parts.append(text)

            current_len = end + 1

        prompt_parts.append(f"\n--- Task ---\nQuestion: {query}\nAnswer:")

        return "\n".join(prompt_parts), exemplar_metadata

    def assemble_from_ids(
        self,
        query: str,
        exemplar_ids: List[str],
        cache: ExemplarCache,
        query_meta: Dict[str, Any] = None,
    ) -> Tuple[str, List[Dict]]:

        db_id = self._extract_db_id(query_meta)

        if db_id and self.sql_prompt_generator:

            u_shaped_ids = self._get_u_shaped_order(exemplar_ids)

            exemplars = []

            for eid in u_shaped_ids:

                content = cache.get(eid)

                if not content:

                    continue

                exemplars.append({"id": eid, "content": content})

            return self._assemble_sql(query, exemplars, db_id)

        prompt_parts = [f"System: {self.instruction}\n", "Reference Examples:"]

        exemplar_metadata = []

        u_shaped_ids = self._get_u_shaped_order(exemplar_ids)

        current_len = sum(len(p) + 1 for p in prompt_parts)

        valid_count = 0

        for eid in u_shaped_ids:

            content = cache.get(eid)

            if not content:

                continue

            valid_count += 1

            text = self.format_exemplar(content, valid_count)

            start = current_len

            end = start + len(text)

            exemplar_metadata.append({"id": eid, "char_span": (start, end)})

            prompt_parts.append(text)

            current_len = end + 1

        prompt_parts.append(f"\n--- Task ---\nQuestion: {query}\nAnswer:")

        final_prompt = "\n".join(prompt_parts)

        return final_prompt, exemplar_metadata

    def assemble_zero_shot(
        self, query: str, query_meta: Dict[str, Any] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:

        db_id = self._extract_db_id(query_meta)

        if db_id and self.sql_prompt_generator:

            prompt = self.sql_prompt_generator.build_prompt(
                question=query,
                db_id=db_id,
                examples_text="None",
                instruction=self.sql_instruction,
            )

            return prompt, []

        prompt = f"Question: {query}\nAnswer:"

        return prompt, []
