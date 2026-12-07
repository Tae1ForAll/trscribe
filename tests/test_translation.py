"""LLM translation tests with mocked providers: no network calls or real keys."""
import contextlib
import io
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from pydantic import SecretStr, ValidationError

from trscribe.cli import main
from trscribe.core.credential_store import (
    credentials_path, load_credentials, remove_api_key, resolve_api_key, save_api_key,
)
from trscribe.core.languages import Lang
from trscribe.core.translator import CueBatch, TranslatedCue, translate_segments
from trscribe.interactive import run_interactive, SessionSettings
from trscribe.model.options import LLMProvider, SubtitleSegment, TranslationRequest

KEY = 'sk-test-0123456789abcdef'


def fake_translator(prefix='T:'):
    """Return a batch translator that echoes ids with a prefix, like an LLM would."""
    import json

    def translate(system, payload):
        cues = json.loads(payload)['cues']
        return CueBatch(translations=[TranslatedCue(id=c['id'], text=prefix + c['text']) for c in cues])
    return translate


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = {'XDG_CONFIG_HOME': self.temp.name}
        patcher = patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ('ANTHROPIC_API_KEY', 'OPENAI_API_KEY'):
            os.environ.pop(name, None)
        self.segments = [SubtitleSegment(start=i, end=i + 0.5, text=f'line {i}') for i in range(5)]

    def test_key_store_round_trip_and_permissions(self):
        """Save keys owner-only, resolve by priority, and remove them."""
        save_api_key(LLMProvider.OPENAI, KEY)
        self.assertEqual(stat.S_IMODE(credentials_path().stat().st_mode), 0o600)
        self.assertEqual(load_credentials().keys[LLMProvider.OPENAI], KEY)
        self.assertEqual(resolve_api_key(LLMProvider.OPENAI).get_secret_value(), KEY)
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'env-key-12345678'}):
            self.assertEqual(resolve_api_key(LLMProvider.OPENAI).get_secret_value(), 'env-key-12345678')
            explicit = SecretStr('explicit-key-1234')
            self.assertIs(resolve_api_key(LLMProvider.OPENAI, explicit), explicit)
        self.assertIsNone(resolve_api_key(LLMProvider.ANTHROPIC))
        self.assertTrue(remove_api_key(LLMProvider.OPENAI))
        self.assertFalse(remove_api_key(LLMProvider.OPENAI))
        with self.assertRaises(ValidationError):
            save_api_key(LLMProvider.OPENAI, 'bad key with spaces')

    def test_translation_keeps_timing_and_batches(self):
        """Translate across batches, keeping cue timings and order."""
        request = TranslationRequest(target_lang=Lang('ko'), batch_size=2)
        calls = []
        base = fake_translator()

        def counting(system, payload):
            calls.append(payload)
            self.assertIn('"ko"', system)
            return base(system, payload)
        with patch('trscribe.core.translator.batch_translator', return_value=counting), \
             contextlib.redirect_stderr(io.StringIO()):
            result = translate_segments(self.segments, request)
        self.assertEqual(len(calls), 3)
        self.assertEqual([s.text for s in result], [f'T:line {i}' for i in range(5)])
        self.assertEqual([(s.start, s.end) for s in result], [(s.start, s.end) for s in self.segments])

    def test_mismatched_response_is_rejected(self):
        """Fail instead of misaligning subtitles when the model drops a cue."""
        def lossy(system, payload):
            return CueBatch(translations=[TranslatedCue(id=0, text='only one')])
        with patch('trscribe.core.translator.batch_translator', return_value=lossy), \
             contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(RuntimeError):
                translate_segments(self.segments, TranslationRequest(target_lang=Lang('es')))

    def test_request_validation(self):
        """Reject unknown languages, providers, and malformed model names."""
        for kwargs in [{'target_lang': 'xx'}, {'target_lang': Lang('ko'), 'provider': 'gemini'},
                       {'target_lang': Lang('ko'), 'model': 'bad model'}]:
            with self.assertRaises(ValidationError):
                TranslationRequest(**kwargs)
        self.assertEqual(TranslationRequest(target_lang=Lang('ko'), provider=LLMProvider.OPENAI).model_name, 'gpt-5')

    def test_cli_writes_original_and_translated_files(self):
        """Write movie.srt and movie.ko.srt, saving the key when asked."""
        media = Path(self.temp.name) / 'movie.wav'
        media.write_bytes(b'input')
        with patch('trscribe.core.transcribe_generator.generate_subtitles', return_value=self.segments), \
             patch('trscribe.core.translator.batch_translator', return_value=fake_translator()) as factory, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(['transcribe', str(media), '--translate-to', 'ko', '--llm-provider', 'openai',
                         '--api-key', KEY, '--save-api-key'])
        self.assertEqual(code, 0)
        self.assertIn('line 0', media.with_suffix('.srt').read_text())
        self.assertIn('T:line 0', (Path(self.temp.name) / 'movie.ko.srt').read_text())
        request = factory.call_args.args[0]
        self.assertEqual(request.provider, LLMProvider.OPENAI)
        self.assertEqual(request.api_key.get_secret_value(), KEY)
        self.assertEqual(load_credentials().keys[LLMProvider.OPENAI], KEY)

    def test_cli_refuses_existing_translated_output_before_transcribing(self):
        """Check the translated output path before spending time on transcription."""
        media = Path(self.temp.name) / 'movie.wav'
        media.write_bytes(b'input')
        (Path(self.temp.name) / 'movie.es.srt').write_text('keep')
        with patch('trscribe.core.transcribe_generator.generate_subtitles') as generate, \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['transcribe', str(media), '--translate-to', 'es']), 1)
        generate.assert_not_called()

    def test_api_key_subcommand(self):
        """Save from stdin, list masked, and remove a key."""
        with patch('sys.stdin', io.StringIO(KEY + '\n')), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['api-key', 'set', 'anthropic']), 0)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(['api-key', 'list'])
        self.assertIn('anthropic: ********cdef', output.getvalue())
        self.assertNotIn(KEY, output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            main(['api-key', 'remove', 'anthropic'])
        self.assertEqual(load_credentials().keys, {})

    def test_interactive_translation_prompts_and_saves_key(self):
        """Ask for the target language, provider, model, and a hidden key that can be saved."""
        media = Path(self.temp.name) / 'clip.wav'
        media.write_bytes(b'input')
        inputs = [str(media), '', '', '', '', 'ja', 'openai', '', 'y']
        with patch('builtins.input', side_effect=inputs), \
             patch('trscribe.interactive.getpass', return_value=KEY), \
             patch('trscribe.cli.execute_transcription') as execute, \
             contextlib.redirect_stdout(io.StringIO()):
            run_interactive(SessionSettings())
        translation = execute.call_args.args[2]
        self.assertEqual(translation.target_lang, Lang('ja'))
        self.assertEqual(translation.model_name, 'gpt-5')
        self.assertEqual(load_credentials().keys[LLMProvider.OPENAI], KEY)


if __name__ == '__main__':
    unittest.main()
