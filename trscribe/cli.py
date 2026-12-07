"""Command-line interface for trscribe and python -m trscribe."""

import argparse
from pathlib import Path
import sys


def entrypoint():
    """Prepare CUDA libraries and run the installed command, accepting a media path directly."""
    from trscribe.core.environment import setup

    setup()
    arguments = sys.argv[1:]
    if not arguments:
        from trscribe.interactive import interactive_main

        return interactive_main()
    elif arguments[0] not in {"transcribe", "check-device", "api-key", "-h", "--help"}:
        arguments = ["transcribe", *arguments]
    return main(arguments)


def parser():
    """Build the command-line parser for transcription and device diagnostics."""
    from trscribe.model.options import LLMProvider, ModelSize

    providers = [provider.value for provider in LLMProvider]
    root = argparse.ArgumentParser(description="Transcribe audio/video to SRT, VTT, or ASS using faster-whisper.")
    commands = root.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-device", help="Check CUDA compatibility without downloading a model")
    check.add_argument("--device-index", type=int, default=0)
    check.add_argument("--json", action="store_true", help="Print a machine-readable report")
    check.add_argument("--require-cuda", action="store_true", help="Exit with status 1 if CUDA is unavailable")

    # manage saved LLM API keys
    keys = commands.add_parser("api-key", help="Save, remove, or list LLM API keys used for translation")
    key_actions = keys.add_subparsers(dest="key_action", required=True)
    key_set = key_actions.add_parser("set", help="Save a key (prompted with hidden input, or read from stdin)")
    key_set.add_argument("provider", choices=providers)
    key_remove = key_actions.add_parser("remove", help="Delete a saved key")
    key_remove.add_argument("provider", choices=providers)
    key_actions.add_parser("list", help="Show which providers have a saved key")

    # command to transcribe audio/video to subtitles
    transcribe = commands.add_parser("transcribe", help="Generate subtitles (first use downloads model weights)")
    transcribe.add_argument("input", type=Path)
    transcribe.add_argument("-o", "--output", type=Path)
    transcribe.add_argument("-f", "--format", choices=["srt", "vtt", "ass"], default="srt")

    # model options
    transcribe.add_argument(
        "--model",
        default=ModelSize.SMALL.value,
        choices=[model.value for model in ModelSize],
    )

    transcribe.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    transcribe.add_argument("--device-index", type=int, default=0)
    transcribe.add_argument("--compute-type", default="auto")
    transcribe.add_argument("--language", help="Whisper language code; default: automatic detection")
    transcribe.add_argument("--beam-size", type=int, default=5)
    transcribe.add_argument("--extra-display-time", type=float, default=0.0)
    transcribe.add_argument("--vad-filter", action="store_true")
    transcribe.add_argument("--translate", action="store_true", help="Translate speech into English")
    transcribe.add_argument("--overwrite", action="store_true")
    transcribe.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize audio to mono 16 kHz WAV before transcription (requires FFmpeg)",
    )

    # LLM translation of the generated subtitles
    llm = transcribe.add_argument_group("LLM translation")
    llm.add_argument("--translate-to", metavar="LANG", help="Also write subtitles translated into LANG (e.g. ko, es)")
    llm.add_argument("--llm-provider", choices=providers, default=LLMProvider.ANTHROPIC.value)
    llm.add_argument("--llm-model", help="Model name; default: claude-opus-5-5 (anthropic) or gpt-5 (openai)")
    llm.add_argument(
        "--api-key",
        help="API key for this run (prefer `api-key set` or an environment variable: command-line "
        "arguments are visible in shell history and process lists)",
    )
    llm.add_argument("--save-api-key", action="store_true", help="Save the --api-key value for later runs")
    return root


def main(argv=None):
    """Run the selected CLI command and return its process exit status."""
    args = parser().parse_args(argv)
    try:
        from trscribe.core.device import check_device

        if args.command == "check-device":
            report = check_device(args.device_index)
            if args.json:
                print(report.model_dump_json(indent=2))
            else:
                print(f'CUDA preflight: {"passed" if report.cuda_available else "unavailable"}')
                print(f"Visible CUDA devices: {report.device_count}")
                print(f'CUDA compute types: {", ".join(report.compute_types) or "none"}')
                print(f'CPU compute types: {", ".join(report.cpu_compute_types) or "none"}')
                for issue in report.issues:
                    print(f"- {issue}")
                print(report.note)
            return 1 if args.require_cuda and not report.cuda_available else 0

        if args.command == "api-key":
            return manage_api_keys(args)

        from trscribe.core.languages import Lang
        from pydantic import SecretStr
        from trscribe.model.options import (
            DeviceType,
            ExportRequest,
            LLMProvider,
            ModelSize,
            TranscriptionRequest,
            TranscribeOptions,
            TranslationRequest,
        )

        request = TranscriptionRequest(
            file_input=args.input,
            model_size=ModelSize(args.model),
            device_type=DeviceType(args.device),
            device_index=args.device_index,
            normalize=args.normalize,
            compute_type=args.compute_type,
            lang=Lang(args.language) if args.language else None,
            extra_display_time=args.extra_display_time,
            options=TranscribeOptions(
                beam_size=args.beam_size,
                vad_filter=args.vad_filter,
                task="translate" if args.translate else "transcribe",
            ),
        )
        output = ExportRequest(
            path=args.output or args.input.with_suffix("." + args.format), format=args.format, overwrite=args.overwrite
        )

        translation = None
        if args.translate_to:
            translation = TranslationRequest(
                target_lang=Lang(args.translate_to),
                provider=LLMProvider(args.llm_provider),
                model=args.llm_model,
                api_key=SecretStr(args.api_key) if args.api_key else None,
            )
        if args.save_api_key:
            if not args.api_key:
                raise ValueError("--save-api-key needs --api-key")
            from trscribe.core.credential_store import save_api_key

            path = save_api_key(LLMProvider(args.llm_provider), args.api_key)
            print(f"Saved {args.llm_provider} API key to {path}")

        return execute_transcription(request, output, translation)

    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


def manage_api_keys(args):
    """Handle the api-key set/remove/list subcommands."""
    from getpass import getpass
    from trscribe.core.credential_store import credentials_path, load_credentials, mask, remove_api_key, save_api_key
    from trscribe.model.options import LLMProvider

    if args.key_action == "list":
        saved = load_credentials().keys
        for provider in LLMProvider:
            key = saved.get(provider)
            print(f"{provider.value}: {mask(key) if key else 'not saved'}")
        print(f"File: {credentials_path()}")
        return 0
    provider = LLMProvider(args.provider)
    if args.key_action == "remove":
        removed = remove_api_key(provider)
        print(f"Removed {provider.value} API key." if removed else f"No saved {provider.value} API key.")
        return 0
    key = getpass(f"{provider.value} API key (input hidden): ") if sys.stdin.isatty() else sys.stdin.readline()
    path = save_api_key(provider, key.strip())
    print(f"Saved {provider.value} API key to {path}")
    return 0


def translated_path(path: Path, lang) -> Path:
    """Name the translated file after the original, e.g. movie.srt -> movie.ko.srt."""
    return path.with_name(f"{path.stem}.{lang.value}{path.suffix}")


def execute_transcription(request, output, translation=None):
    """Generate and export validated requests shared by CLI and interactive mode."""
    from trscribe.model.options import TranscriptionRequest, ExportRequest, TranslationRequest
    from trscribe.core.file_manager import FileManager, FileType
    from trscribe.core.transcribe_generator import generate_subtitles

    request = TranscriptionRequest.model_validate(request)
    output = ExportRequest.model_validate(output)
    if output.path.resolve() == request.file_input.resolve():
        raise ValueError("Output must not replace the input media")
    if output.path.exists() and not output.overwrite:
        raise FileExistsError(f"Output exists: {output.path}; use --overwrite to replace it")
    if translation is not None:
        translation = TranslationRequest.model_validate(translation)
        translated_output = translated_path(output.path, translation.target_lang)
        if translated_output.exists() and not output.overwrite:
            raise FileExistsError(f"Output exists: {translated_output}; use --overwrite to replace it")

    segments = generate_subtitles(
        str(request.file_input),
        request.model_size,
        request.device_type,
        request.lang,
        request.extra_display_time,
        compute_type=request.compute_type,
        device_index=request.device_index,
        normalize=request.normalize,
        **request.options.model_dump(),
    )
    FileManager.export_subtitles(segments, FileType(output.format), output.path, overwrite=output.overwrite)
    print(f"Saved {len(segments)} subtitles to {output.path}")

    if translation is not None:
        from trscribe.core.translator import translate_segments

        translated = translate_segments(segments, translation)
        FileManager.export_subtitles(translated, FileType(output.format), translated_output, overwrite=output.overwrite)
        print(f"Saved {len(translated)} translated subtitles to {translated_output}")
    return 0
