"""Translate subtitle cues with an LLM (Anthropic Claude or OpenAI), keeping their timings."""

import json
from typing import Callable

from pydantic import BaseModel, Field
from trscribe.core.credential_store import resolve_api_key
from trscribe.core.progress import report_stage
from trscribe.model.options import LLMProvider, SubtitleSegment, TranslationRequest

# Models that accept Anthropic's server-side refusal fallback.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

SYSTEM_PROMPT = """You translate video subtitles.
Translate every cue into the language with ISO 639 code "{lang}".
Rules:
- Return exactly one translation per input cue, with the same id.
- Keep each translation about as short as the original so it fits on screen.
- Keep line breaks inside a cue where they make sense; do not merge or split cues.
- Translate meaning naturally, using earlier cues as context; keep names as they are.
- If a cue is already in the target language, or is only a sound or symbol, return it unchanged."""


class TranslatedCue(BaseModel):
    id: int
    text: str


class CueBatch(BaseModel):
    translations: list[TranslatedCue]


BatchTranslator = Callable[[str, str], CueBatch]


def _anthropic_translator(request: TranslationRequest) -> BatchTranslator:
    """Build a batch translator that calls Claude with structured output."""
    import anthropic

    key = request.api_key.get_secret_value() if request.api_key else None
    client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    model = request.model_name

    def translate(system: str, payload: str) -> CueBatch:
        extra = {}
        if model in FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            response = client.beta.messages.parse(
                model=model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": payload}],
                output_format=CueBatch,
                **extra,
            )
        except anthropic.AuthenticationError as exc:
            raise RuntimeError("Anthropic rejected the API key") from exc
        except anthropic.PermissionDeniedError as exc:
            raise RuntimeError(f"Anthropic API key lacks permission: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise RuntimeError(f"Unknown Anthropic model: {model}") from exc
        except anthropic.RateLimitError as exc:
            raise RuntimeError("Anthropic rate limit reached; try again later") from exc
        except anthropic.APIStatusError as exc:
            raise RuntimeError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise RuntimeError("Cannot reach the Anthropic API; check your connection") from exc
        except anthropic.AnthropicError as exc:
            raise RuntimeError(f"Anthropic client error: {exc}") from exc
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to translate this batch")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Translation was cut off; lower the batch size")
        if response.parsed_output is None:
            raise RuntimeError("Claude returned no translation")
        return response.parsed_output

    return translate


def _openai_translator(request: TranslationRequest) -> BatchTranslator:
    """Build a batch translator that calls OpenAI's Responses API with structured output."""
    import openai

    key = request.api_key.get_secret_value() if request.api_key else None
    model = request.model_name
    try:
        client = openai.OpenAI(api_key=key) if key else openai.OpenAI()
    except openai.OpenAIError as exc:
        raise RuntimeError(f"OpenAI client error: {exc}") from exc

    def translate(system: str, payload: str) -> CueBatch:
        try:
            response = client.responses.parse(model=model, instructions=system, input=payload, text_format=CueBatch)
        except openai.AuthenticationError as exc:
            raise RuntimeError("OpenAI rejected the API key") from exc
        except openai.PermissionDeniedError as exc:
            raise RuntimeError(f"OpenAI API key lacks permission: {exc.message}") from exc
        except openai.NotFoundError as exc:
            raise RuntimeError(f"Unknown OpenAI model: {model}") from exc
        except openai.RateLimitError as exc:
            raise RuntimeError("OpenAI rate limit reached; try again later") from exc
        except openai.APIStatusError as exc:
            raise RuntimeError(f"OpenAI API error ({exc.status_code}): {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise RuntimeError("Cannot reach the OpenAI API; check your connection") from exc
        except openai.OpenAIError as exc:
            raise RuntimeError(f"OpenAI client error: {exc}") from exc
        if response.output_parsed is None:
            raise RuntimeError("OpenAI returned no translation (possibly a refusal)")
        return response.output_parsed

    return translate


def batch_translator(request: TranslationRequest) -> BatchTranslator:
    """Return the provider-specific function that translates one batch."""
    if request.provider == LLMProvider.ANTHROPIC:
        return _anthropic_translator(request)
    return _openai_translator(request)


def translate_segments(segments, request: TranslationRequest) -> list[SubtitleSegment]:
    """Translate cue text in batches, keeping every cue's timing and order."""
    request = TranslationRequest.model_validate(request)
    request = request.model_copy(update={"api_key": resolve_api_key(request.provider, request.api_key)})
    validated = [SubtitleSegment.model_validate(s, from_attributes=True) for s in segments]
    if not validated:
        return []

    translate = batch_translator(request)
    system = SYSTEM_PROMPT.format(lang=request.target_lang.value)
    result: list[SubtitleSegment] = []
    total = len(validated)
    for first in range(0, total, request.batch_size):
        batch = validated[first : first + request.batch_size]
        report_stage(
            f"Translating cues {first + 1}-{first + len(batch)} of {total} "
            f"to {request.target_lang.value} with {request.provider.value} ({request.model_name})..."
        )
        payload = json.dumps(
            {"cues": [{"id": first + i, "text": cue.text.strip()} for i, cue in enumerate(batch)]},
            ensure_ascii=False,
        )
        translated = {cue.id: cue.text for cue in translate(system, payload).translations}
        expected = set(range(first, first + len(batch)))
        if set(translated) != expected:
            missing = sorted(expected - set(translated))
            raise RuntimeError(f"Translation response did not match the input cues (missing ids: {missing[:10]})")
        for i, cue in enumerate(batch):
            text = translated[first + i].strip() or cue.text
            result.append(SubtitleSegment(start=cue.start, end=cue.end, text=text))
    return result
