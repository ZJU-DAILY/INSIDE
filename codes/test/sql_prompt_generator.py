import json

import os

from typing import Any, Dict, List, Optional


class SQLPromptGenerator:

    def __init__(self, tables_json_path: str):

        self.tables_json_path = tables_json_path

        self.schema_map: Dict[str, Dict[str, Any]] = {}

        self._load_tables()

    def _load_tables(self) -> None:

        if not os.path.exists(self.tables_json_path):

            raise FileNotFoundError(f"tables.json not found: {self.tables_json_path}")

        with open(self.tables_json_path, "r", encoding="utf-8") as f:

            raw = json.load(f)

        if not isinstance(raw, list):

            raise ValueError("Spider tables.json should be a list of DB schemas")

        for item in raw:

            db_id = item.get("db_id")

            if not db_id:

                continue

            self.schema_map[db_id] = item

    def has_db(self, db_id: str) -> bool:

        return db_id in self.schema_map

    def build_schema_text(self, db_id: str) -> str:

        schema = self.schema_map.get(db_id)

        if not schema:

            return f"[Schema Missing] db_id={db_id}"

        table_names = (
            schema.get("table_names_original") or schema.get("table_names") or []
        )

        column_names = (
            schema.get("column_names_original") or schema.get("column_names") or []
        )

        primary_keys = set(schema.get("primary_keys") or [])

        foreign_keys = schema.get("foreign_keys") or []

        table_to_columns: Dict[int, List[str]] = {
            i: [] for i in range(len(table_names))
        }

        table_to_pks: Dict[int, List[str]] = {i: [] for i in range(len(table_names))}

        for col_idx, col_item in enumerate(column_names):

            if not isinstance(col_item, list) or len(col_item) != 2:

                continue

            table_idx, col_name = col_item

            if table_idx == -1:

                continue

            if table_idx not in table_to_columns:

                continue

            col_name = str(col_name)

            table_to_columns[table_idx].append(col_name)

            if col_idx in primary_keys:

                table_to_pks[table_idx].append(col_name)

        lines: List[str] = []

        for table_idx, table_name in enumerate(table_names):

            cols = table_to_columns.get(table_idx, [])

            pks = table_to_pks.get(table_idx, [])

            cols_text = ", ".join(cols) if cols else ""

            pk_text = ", ".join(pks) if pks else "None"

            lines.append(
                f"Table {table_name}: columns [{cols_text}]. Primary Key: {pk_text}."
            )

        fk_lines: List[str] = []

        for pair in foreign_keys:

            if not isinstance(pair, list) or len(pair) != 2:

                continue

            src_idx, dst_idx = pair

            src = self._resolve_column_ref(column_names, table_names, src_idx)

            dst = self._resolve_column_ref(column_names, table_names, dst_idx)

            if src and dst:

                fk_lines.append(f"{src} references {dst}")

        fk_text = "; ".join(fk_lines) if fk_lines else "None"

        lines.append(f"Foreign Keys: {fk_text}.")

        return "\n".join(lines)

    def _resolve_column_ref(
        self,
        column_names: List[Any],
        table_names: List[str],
        col_idx: int,
    ) -> Optional[str]:

        if col_idx < 0 or col_idx >= len(column_names):

            return None

        item = column_names[col_idx]

        if not isinstance(item, list) or len(item) != 2:

            return None

        table_idx, col_name = item

        if table_idx < 0 or table_idx >= len(table_names):

            return None

        return f"{table_names[table_idx]}.{col_name}"

    def build_prompt(
        self,
        question: str,
        db_id: str,
        examples_text: str = "None",
        instruction: Optional[str] = None,
    ) -> str:

        inst = instruction or (
            "Generate a correct SQL query for the given question based on the schema. "
            "Return SQL only."
        )

        schema_text = self.build_schema_text(db_id)

        return (
            f"Instruction: {inst}\n"
            f"Schema:\n"
            f"{schema_text}\n"
            f"Example: {examples_text}\n"
            f"Question: {question}\n"
            f"SQL:"
        )
