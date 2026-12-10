"""RAGAS faithfulness + context precision with ONE fixed judge model for every provider under test
(otherwise each model would grade itself).

    pip install "ragas>=0.2" langchain-openai     # judge = Azure OpenAI (default)
    python eval/run_eval.py --providers gemini,claude,azure_openai --ragas --judge azure_openai
"""

from __future__ import annotations

from typing import Any

from finagent.config import Settings, get_settings


def judge_llm(provider: str, settings: Settings | None = None):
    settings = settings or get_settings()
    if provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(azure_endpoint=settings.azure_openai_endpoint, api_key=settings.azure_openai_api_key,
                               api_version=settings.azure_openai_api_version,
                               azure_deployment=settings.azure_openai_chat_deployment, temperature=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.gemini_model, google_api_key=settings.gemini_api_key,
                                      temperature=0)
    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=settings.claude_model, api_key=settings.anthropic_api_key, temperature=0)
    raise ValueError(f"no judge for provider {provider}")


def run_ragas(records: list[dict[str, Any]], judge: str) -> dict[str, dict[str, float]]:
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference

    rows = [r for r in records if r["contexts"] and r["reference"] and not r["refused"] and r["answer"]]
    if not rows:
        return {}
    ds = EvaluationDataset.from_list([{
        "user_input": r["question"], "response": r["answer"],
        "retrieved_contexts": r["contexts"], "reference": r["reference"],
    } for r in rows])
    result = evaluate(ds, metrics=[Faithfulness(), LLMContextPrecisionWithReference()],
                      llm=LangchainLLMWrapper(judge_llm(judge)), show_progress=True)
    df = result.to_pandas()
    out: dict[str, dict[str, float]] = {}
    for i, r in enumerate(rows):
        out[r["id"]] = {"faithfulness": float(df.iloc[i]["faithfulness"]),
                        "context_precision": float(df.iloc[i]["llm_context_precision_with_reference"])}
    return out
