import threading
from typing import Optional

from langchain_core.messages import HumanMessage
from openai import OpenAI
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from FlagEmbedding import FlagReranker

from knowledge.utils.clients.base import BaseClientManager, logger

load_dotenv(override=True)


class AIClients(BaseClientManager):
    """Clients for language, vision, embedding, and reranking models."""

    _openai_client: Optional[OpenAI] = None
    _openai_lock = threading.Lock()

    _deepseek_llm_client: Optional[ChatDeepSeek] = None
    _deepseek_lock = threading.Lock()

    _bge_m3_client: Optional[BGEM3EmbeddingFunction] = None
    _bge_m3_client_lock = threading.Lock()

    _bge_reranker_client: Optional[FlagReranker] = None
    _bge_reranker_lock = threading.Lock()


    # ──  VLM ──
    @classmethod
    def get_vlm_client(cls) -> OpenAI:
        return cls._get_or_create("_openai_client", cls._openai_lock, cls._create_vlm_client)

    @classmethod
    def _create_vlm_client(cls) -> OpenAI:
        try:
            api_key = cls._require_env("OPENAI_API_KEY")
            base_url = cls._require_env("OPENAI_API_BASE")

            client = OpenAI(api_key=api_key, base_url=base_url)
            logger.info(f"Qwen client initialized (base_url={base_url})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Could not create the Qwen client: {e}")
            raise ConnectionError(f"Qwen connection failed: {e}") from e

    # ── LLM  ──
    @classmethod
    def get_llm_client(cls) -> OpenAI:
        return cls._get_or_create("_deepseek_llm_client", cls._deepseek_lock, cls._create_llm_client)

    @classmethod
    def _create_llm_client(cls) -> OpenAI:
        try:
            api_key = cls._require_env("DEEPSEEK_API_KEY")
            base_url = cls._require_env("DEEPSEEK_API_BASE")
            model = cls._require_env("LLM_MODEL")

            client = ChatDeepSeek(
                model=model,
                api_key=api_key,
            )
            logger.info(f"DeepSeek client initialized (base_url={base_url})")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Could not create the DeepSeek client: {e}")
            raise ConnectionError(f"DeepSeek connection failed: {e}") from e

    # ── bge_m3  ──
    @classmethod
    def get_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        return cls._get_or_create("_bge_m3_client", cls._bge_m3_client_lock, cls._create_bge_m3_client)

    @classmethod
    def _create_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        try:
            model_name = cls._require_env("BGE_M3_MODEL")
            device = cls._require_env("BGE_M3_DEVICE")
            fp16 = cls._require_env("BGE_M3_FP16")
            fp16 = fp16.lower() in ("true", "1", "yes")
            client = BGEM3EmbeddingFunction(
                model_name=model_name,
                device=device,
                use_cuda=fp16,
            )

            logger.info(f"BGE-M3 client initialized")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Could not create the BGE-M3 client: {e}")
            raise ConnectionError(f"BGE-M3 connection failed: {e}") from e


    # ── bge_reranker  ──
    @classmethod
    def get_bge_reranker_client(cls) -> FlagReranker:
        return cls._get_or_create("_bge_reranker_client", cls._bge_reranker_lock, cls._create_bge_reranker_client)

    @classmethod
    def _create_bge_reranker_client(cls) -> FlagReranker:
        try:
            model_name = cls._require_env("BGE_RERANKER_MODEL")
            device = cls._require_env("BGE_RERANKER_DEVICE")
            fp16 = cls._require_env("BGE_RERANKER_FP16")
            fp16 = fp16.lower() in ("true", "1", "yes")
            client = FlagReranker(
                model_name_or_path=model_name,
                devices=device,
                use_fp16=fp16,
            )

            logger.info(f"BGE reranker initialized")
            return client

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Could not create the BGE reranker: {e}")
            raise ConnectionError(f"BGE reranker connection failed: {e}") from e

if __name__ == '__main__':
    # client = AIClients.get_llm_client()
    # message = [HumanMessage('给我将一个笑话，要求输出json')]
    # res = client.invoke(input=message, response_format={"type": "json_object"})

    # client = AIClients.get_bge_m3_client()
    # res = client.encode_documents(['你是谁'])
    # print(res)

    client = AIClients.get_bge_reranker_client()
    print(client)
