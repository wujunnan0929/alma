import asyncio
import threading
from typing import List, Dict, Any, Optional, final
import json
import jsonschema
import os
import re
from scipy.spatial.distance import cosine
from openai import AsyncOpenAI
from dotenv import load_dotenv
from logger import get_logger
log = get_logger("main")
load_dotenv(dotenv_path=os.environ.get("DOTENV_PATH"), override=True)

# ---------------- Provider configuration ----------------
# Chat completions use DeepSeek by default (OpenAI-compatible API). Point
# LLM_BASE_URL / LLM_API_KEY at another provider to switch back to OpenAI, etc.
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")

# DeepSeek does not provide an embeddings endpoint, so embeddings default to a
# LOCAL sentence-transformers model (no API key / no network at inference time).
# Set EMBEDDING_BASE_URL to use an OpenAI-compatible embeddings API instead
# (e.g. SiliconFlow, OpenAI, ...), optionally overriding EMBEDDING_API_KEY.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5"
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL") or None
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")


def _is_deepseek(model: Optional[str]) -> bool:
    model = (model or "").lower()
    return "deepseek" in model or "deepseek" in LLM_BASE_URL.lower()


def _extract_json(text: Optional[str]):
    """Parse JSON, tolerating ```json fences emitted by some reasoning models."""
    if not text:
        raise json.JSONDecodeError("Empty model output", "", 0)
    text = text.strip()
    if text.startswith("```"):
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    return json.loads(text)

# ---------------- Hire Agent ----------------
class Agent:
    """
    Asynchronous wrapper for an OpenAI-compatible Chat API (DeepSeek by default).
    Allows custom system prompt, user prompt, and optional JSON schema validation.
    """
    def __init__(
        self, 
        system_prompt: str, 
        output_schema: Optional[Dict] = None,
        model: Optional[str] = 'deepseek-chat',
    ):
        self.model = model
        self.messages: List[Dict] = [{'role':'system','content':system_prompt + (f"""ONLY output a valid JSON object conforming to the schema. The json schema is given below: {json.dumps(output_schema, ensure_ascii=False, indent = 1)}""" if output_schema else "")}]
        self.output_schema = output_schema or None
        self.client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    def get_agent_config(self) -> Dict[str, Any]:
        """Return the current configuration for the agent."""
        config = {
            "model": self.model,
            "model_config": self.config.__dict__,
            "system_prompt": self.messages[0],
            "history": [msg for msg in self.messages[1:]]
        }
        return config

    async def ask(self, user_input, with_full_msg: bool = False, with_history: bool = False, temperature = None, reasoning_effort = None) -> Any:
        """
        Send a user message asynchronously and return the model's response.
        If an output schema is defined, the response will be parsed and validated.
        """
        self.messages.append({'role':'user','content':user_input})
        if not with_history:
            chat_messages = [self.messages[0], self.messages[-1]]
        else:
            # max_history_msgs = 1 + 5 * 2  # keep up to 5 rounds (system + last 10 messages)
            # if len(self.messages) > max_history_msgs:
            #     omitted_msg = {
            #         "role": "system",
            #         "content": f"...omitted {len(self.messages) - max_history_msgs} earlier dialogue turns for brevity..."
            #     }
            #     chat_messages = [self.messages[0], omitted_msg] + self.messages[-(max_history_msgs - 1):]
            #     # print(chat_messages)
            # else:
            chat_messages = [self.messages[0]] + self.messages[1:]

        if with_full_msg:
            chat_messages = user_input
        
        kwargs = {
            'model': self.model,
            'messages': chat_messages
        }
        # print(chat_messages)
        deepseek_reasoner = _is_deepseek(self.model) and "reasoner" in (self.model or "").lower()
        if self.output_schema and not deepseek_reasoner:
            kwargs['response_format'] = {"type": "json_object"}
        if temperature and not deepseek_reasoner:
            kwargs['temperature'] = temperature
        if reasoning_effort and not _is_deepseek(self.model):
            kwargs['reasoning_effort'] = reasoning_effort
        try:
            resp = await self.client.chat.completions.create(**kwargs)
        except Exception as e:
            print(e)
            raise
        # print(resp)
        from agents.base import GLOBAL_TOKEN_TRACKER
        if GLOBAL_TOKEN_TRACKER is not None and hasattr(resp, "usage"):
            # print(resp.usage)
            await GLOBAL_TOKEN_TRACKER.update(model_name=self.model, usage=resp.usage)

        answer = resp.choices[0].message.content
        if not answer or answer.strip() == "":
            answer = "Error occur when generating answer."
            print('Error occur when generating answer.')
        
        self.messages.append({'role':'assistant','content':answer})

        # --- Parse according to output schema if provided ---
        if self.output_schema:
            try:
                # print(answer)
                parsed = _extract_json(answer)
                jsonschema.validate(instance=parsed, schema=self.output_schema)
                # print(parsed)
                return parsed
            except json.JSONDecodeError:
                log.warning(f"fail to parse: {answer}")
                print(f"fail to parse: {answer}")
                return {"error": "Model output is not valid JSON.", "raw_output": answer}
            except jsonschema.ValidationError as e:
                log.warning(f"fail to parse: {answer}")
                print(f"fail to parse: {answer}")
                return {"error": f"Output does not match schema: {e.message}", "raw_output": answer}

        return answer  # Return raw string if no schema is provided

class Embedding:
    """
    Embedding manager for single/batch embeddings and similarity computation.

    Backend selection:
      - By default uses a LOCAL sentence-transformers model (no API key, no
        network at inference time). Model name comes from EMBEDDING_MODEL
        (default BAAI/bge-small-en-v1.5).
      - If EMBEDDING_BASE_URL is set, uses an OpenAI-compatible embeddings API
        (e.g. SiliconFlow, OpenAI, ...) instead.
    """

    def __init__(self, model: Optional[str] = None, retries: int = 3, retry_delay: float = 1.0):
        """
        :param model: embedding model name (local HF model id, or API model id
                      when EMBEDDING_BASE_URL is set). Defaults to EMBEDDING_MODEL.
        :param retries: number of retry attempts for API calls (API backend only)
        :param retry_delay: delay between retries in seconds (API backend only)
        """
        self.model = model or EMBEDDING_MODEL
        self.retries = retries
        self.retry_delay = retry_delay
        self._local_model = None
        self._local_lock = threading.Lock()

        self._use_api = bool(EMBEDDING_BASE_URL)
        self.client = None
        if self._use_api:
            client_kwargs = {"api_key": EMBEDDING_API_KEY, "base_url": EMBEDDING_BASE_URL}
            self.client = AsyncOpenAI(**client_kwargs)

    # -------- local backend --------
    def _get_local_model(self):
        if self._local_model is None:
            with self._local_lock:
                if self._local_model is None:
                    from sentence_transformers import SentenceTransformer
                    log.info(f"[Embedding] Loading local embedding model: {self.model}")
                    self._local_model = SentenceTransformer(self.model)
        return self._local_model

    def _encode_local(self, texts: List[str]) -> List[List[float]]:
        model = self._get_local_model()
        # normalize_embeddings=True makes cosine similarity == dot product.
        return model.encode(texts, normalize_embeddings=True).tolist()

    def __call__(self, texts: List[str]) -> List[List[float]]:
        """
        Safe synchronous entry point that works both inside and outside async loops.
        """
        if not texts:
            return []

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No event loop → safe to use asyncio.run
            return asyncio.run(self.get_batch_embeddings(texts))

        # Already inside an async loop → offload to background thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(lambda: asyncio.run(self.get_batch_embeddings(texts)))
            return future.result()

    async def get_embedding(self, text: str) -> List[float]:
        """
        Compute embedding for a single text string asynchronously.
        """
        assert isinstance(text, str)
        if self._use_api:
            return (await self._api_embed([text]))[0]
        return (await asyncio.to_thread(self._encode_local, [text]))[0]

    async def get_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Compute embeddings for a batch of texts asynchronously.
        """
        if self._use_api:
            return await self._api_embed(texts)
        return await asyncio.to_thread(self._encode_local, texts)

    async def _api_embed(self, texts: List[str]) -> List[List[float]]:
        """
        OpenAI-compatible embeddings API with retries. Updates the global
        token tracker when usage info is returned.
        """
        attempt = 0
        final_error = ''
        while attempt < self.retries:
            try:
                resp = await self.client.embeddings.create(model=self.model, input=texts)

                from agents.base import GLOBAL_TOKEN_TRACKER
                if GLOBAL_TOKEN_TRACKER is not None and hasattr(resp, "usage"):
                    await GLOBAL_TOKEN_TRACKER.update(model_name=self.model, usage=resp.usage)

                return [item.embedding for item in resp.data]
            except Exception as e:
                attempt += 1
                log.error(f"[EmbeddingManager] Attempt {attempt} failed: {e}")
                final_error = e
                await asyncio.sleep(self.retry_delay)
        raise RuntimeError(f"Failed to get embeddings after {self.retries} attempts, with error: {final_error}")

    @staticmethod
    async def compute_similarity(emb1: List[float], emb2: List[float], metric: str = "cosine") -> float:
        """
        Asynchronously compute cosine similarity between two embeddings.
        """
        if metric == "cosine":
            # Offload to a thread to avoid blocking the event loop
            return await asyncio.to_thread(lambda: 1 - cosine(emb1, emb2))
        else:
            log.error(f"Unsupported similarity metric: {metric}")
            raise ValueError(f"Unsupported similarity metric: {metric}")

    @staticmethod
    async def compute_one_to_group_similarity(
        emb: List[float],
        group_emb: List[List[float]],
        metric: str = "cosine"
    ) -> List[float]:
        """
        Asynchronously compute similarity between one embedding and a group of embeddings.
        """
        if not group_emb:
            return []
        # Launch similarity computations concurrently
        tasks = [Embedding.compute_similarity(emb, g_emb, metric=metric) for g_emb in group_emb]
        return await asyncio.gather(*tasks)

    def embed_query(self, text: str) -> List[float]:
        """
        For Chroma compatibility: used when querying the collection.
        Runs the embedding function in a blocking way.
        """
        return self([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        For Chroma compatibility: used when adding documents to the collection.
        """
        return self(texts)
