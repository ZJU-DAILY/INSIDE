import os

import google.generativeai as genai

from google.generativeai.types import HarmCategory, HarmBlockThreshold


class GeminiClient:

    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gemini-2.5-flash",
        proxy_url: str = "http://127.0.0.1:59853",
    ):

        if proxy_url:

            os.environ["http_proxy"] = proxy_url

            os.environ["https_proxy"] = proxy_url

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:

            print(
                "[GeminiClient] Warning: API Key not found. Please set GEMINI_API_KEY."
            )

            self.model = None

        else:

            genai.configure(api_key=self.api_key)

            self.model_name = model_name

            self.model = genai.GenerativeModel(self.model_name)

    def generate(self, query: str, system_prompt: str = None) -> str:

        if not self.model:

            return "Error: Gemini Client Not Configured"

        default_system = (
            "You are a direct and concise knowledge engine. "
            "Answer the question directly without any introduction, pleasantries, or explanation. "
            "The answer should be suitable for use as a ground truth label."
        )

        actual_system = system_prompt if system_prompt else default_system

        full_prompt = f"{actual_system}\n\nQuestion: {query}"

        try:

            generation_config = genai.types.GenerationConfig(
                max_output_tokens=256,
                temperature=0.3,
            )

            safety_settings = {
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            }

            response = self.model.generate_content(
                full_prompt,
                generation_config=generation_config,
                safety_settings=safety_settings,
            )

            return response.text.strip()

        except Exception as e:

            print(f"[Cloud Error] Failed to call Gemini API: {e}")

            return f"Error: {str(e)}"
