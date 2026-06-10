import os

from openai import OpenAI


class DeepSeekClient:

    def __init__(self, api_key: str = None, model_name: str = "deepseek-chat"):

        self.api_key = (
            api_key
            or os.getenv("DEEPSEEK_API_KEY")
            or ""
        )

        if not self.api_key:

            print("[CloudClient] Warning: API Key not found.")

            self.client = None

        else:

            self.client = OpenAI(
                api_key=self.api_key, base_url="https://api.deepseek.com"
            )

        self.model_name = model_name

    @staticmethod
    def _extract_usage(usage_obj):

        if not usage_obj:

            return {"input_tokens": None, "output_tokens": None}

        return {
            "input_tokens": getattr(usage_obj, "prompt_tokens", None),
            "output_tokens": getattr(usage_obj, "completion_tokens", None),
        }

    def generate(
        self,
        query: str,
        system_prompt: str = None,
        return_usage: bool = False,
        query_meta: dict = None,
    ):

        if not self.client:

            if return_usage:

                return {
                    "text": "Error: Cloud Client Not Configured",
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return "Error: Cloud Client Not Configured"

        default_system = (
            "You are a direct and concise knowledge engine. "
            "Answer the question."
            "Strictly output ONLY the answer text. "
        )

        actual_system = system_prompt if system_prompt else default_system

        try:

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": actual_system},
                    {"role": "user", "content": query},
                ],
                max_tokens=256,
                temperature=0.3,
                stream=False,
            )

            text = (response.choices[0].message.content or "").strip()

            usage = self._extract_usage(getattr(response, "usage", None))

            if return_usage:

                return {"text": text, "usage": usage}

            return text

        except Exception as e:

            print(f"[Cloud Error] Failed to call DeepSeek API: {e}")

            if return_usage:

                return {
                    "text": f"Error: {str(e)}",
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return f"Error: {str(e)}"

    def generate_with_usage(
        self, query: str, system_prompt: str = None, query_meta: dict = None
    ):

        return self.generate(
            query, system_prompt=system_prompt, return_usage=True, query_meta=query_meta
        )

    def compare(
        self, question: str, answer_a: str, answer_b: str, return_usage: bool = False
    ):

        if not self.client:

            if return_usage:

                return {
                    "result": -1,
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return -1

        prompt = (
            f"Please act as an impartial judge and evaluate the quality of two responses to the user question.\n"
            f"Question: {question}\n\n"
            f"[Response A]: {answer_a}\n\n"
            f"[Response B]: {answer_b}\n\n"
            f"Which response is better? Consider accuracy, helpfulness, and conciseness.\n"
            f"Output strictly one of the following strings: '[[A]]', '[[B]]', or '[[Tie]]'."
        )

        try:

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )

            content = response.choices[0].message.content

            result = -1

            if "[[A]]" in content:

                result = 0

            elif "[[B]]" in content:

                result = 1

            if return_usage:

                return {
                    "result": result,
                    "usage": self._extract_usage(getattr(response, "usage", None)),
                }

            return result

        except Exception as e:

            print(f"[Cloud Compare Error] {e}")

            if return_usage:

                return {
                    "result": -1,
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return -1

    def judge_correctness(
        self, query: str, response: str, references: list, return_usage: bool = False
    ):

        if not self.client:

            if return_usage:

                return {
                    "result": False,
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return False

        if isinstance(references, list):

            clean_refs = [str(r).strip() for r in references if r]

            refs_str = " | ".join(clean_refs)

        else:

            refs_str = str(references)

        prompt = (
            f"You are an impartial judge for a Question Answering task.\n"
            f"Please evaluate if the [Candidate Answer] is correct based on the [Reference Answers].\n"
            f"The candidate answer is correct if it contains the core information requested, even if the wording is different.\n\n"
            f"Question: {query}\n"
            f"Reference Answers: [{refs_str}]\n"
            f"Candidate Answer: {response}\n\n"
            f"Does the candidate answer correctly answer the question? Please output strictly '[[Yes]]' or '[[No]]'."
        )

        try:

            api_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )

            content = api_response.choices[0].message.content.lower()

            result = "[[yes]]" in content or "yes" in content

            if return_usage:

                return {
                    "result": bool(result),
                    "usage": self._extract_usage(getattr(api_response, "usage", None)),
                }

            return bool(result)

        except Exception as e:

            print(f"[Cloud Judge Error] {e}")

            if return_usage:

                return {
                    "result": False,
                    "usage": {"input_tokens": None, "output_tokens": None},
                }

            return False


import json


class MockCloudClient:

    def __init__(self, cache_file_path):

        self.cache = {}

        print(f"[MockClient] Loading cache from {cache_file_path}...")

        try:

            with open(cache_file_path, "r", encoding="utf-8") as f:

                for line in f:

                    rec = json.loads(line)

                    q = str(rec.get("question", ""))

                    db_id = str(rec.get("db_id", "")).strip()

                    key = rec.get("cache_key") or (f"{q}||{db_id}" if db_id else q)

                    if key:

                        self.cache[key] = rec

            print(f"[MockClient] Loaded {len(self.cache)} records.")

        except FileNotFoundError:

            print("[MockClient] Cache file not found!")

    def _build_key(self, query: str, query_meta: dict = None) -> str:

        db_id = ""

        if isinstance(query_meta, dict):

            db_id = str(query_meta.get("db_id", "")).strip()

        return f"{query}||{db_id}" if db_id else query

    def generate(
        self, query: str, system_prompt: str = None, query_meta: dict = None
    ) -> str:

        key = self._build_key(query, query_meta)

        if key in self.cache:

            return self.cache[key]["cloud_pred"]

        if query in self.cache:

            return self.cache[query]["cloud_pred"]

        return "[Mock] Cache Miss: Answer not found."

    def get_stats(self, query: str):

        return self.cache.get(query, None)
