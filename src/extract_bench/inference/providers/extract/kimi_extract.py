"""Kimi K3 on Moonshot uses page images and a JSON object prompt."""

from extract_bench.inference.providers.extract.chat_extract import PageImageChatProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.utils.model_prices import MOONSHOT_PER_M


@register_provider("kimi_moonshot_extract")
class KimiMoonshotExtractProvider(PageImageChatProvider):
    DEFAULT_MODEL = "kimi-k3"
    BASE_URL = "https://api.moonshot.ai/v1"
    API_KEY_ENV = "MOONSHOT_API_KEY"
    LABEL = "kimi_moonshot"
    # K3 fixes temperature and fits the requested completion to the remaining context.
    # https://platform.kimi.ai/docs/api/chat
    DEFAULT_TEMPERATURE = None
    DEFAULT_MAX_TOKENS = 1_048_576
    TOKEN_LIMIT_PARAM = "max_completion_tokens"
    RATES = MOONSHOT_PER_M
    PRICING_BASIS = "moonshot_kimi_k3"
