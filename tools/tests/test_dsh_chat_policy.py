import importlib.util
import contextlib
import io
from unittest import mock
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('dsh_chat', Path(__file__).resolve().parents[1] / 'dsh-chat.py')
chat = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chat)

class PolicyTest(unittest.TestCase):
    def test_overlay_is_generated_for_every_turn(self):
        for model in chat.MODELS:
            for effort in chat.EFFORTS:
                patch = chat.selection_patch(model, effort)
                for name in chat.DELEGATION_PLUGINS:
                    self.assertIn(f'- id: {name}\n  disabled: true\n', patch)
                self.assertIn('    model: '+chat.MODELS[model]+'\n', patch)
                self.assertIn('    reasoningEffort: '+effort+'\n', patch)

    def test_cli_commands_are_local_and_reject_authorization(self):
        prompts = iter(['/subagents', '/subagents off', '/subagents 1',
                        '/subagents 2', '/subagents 3', '/status', '/help', '/exit'])
        output = io.StringIO()
        with mock.patch('sys.argv', ['dsh-chat']), \
             mock.patch('builtins.open', side_effect=lambda *a, **k: io.StringIO(next(prompts))), \
             mock.patch.object(chat, 'run_turn') as run, \
             contextlib.redirect_stdout(output):
            chat.main()
        run.assert_not_called()
        self.assertEqual(output.getvalue().count('Temporary delegation authorization is currently unsupported'), 3)
        self.assertIn('Subagents: OFF', output.getvalue())
        self.assertIn('/subagents [off|1-3]', output.getvalue())

    def test_installed_headless_composition(self):
        with tempfile.TemporaryDirectory() as tmp:
            patch = Path(tmp) / 'policy.yml'
            patch.write_text(chat.selection_patch('flash', 'high'))
            result = subprocess.run(['dsh', 'headless', '--patch', str(patch), '--dump-config'],
                                    text=True, capture_output=True, check=True)
        for name in chat.DELEGATION_PLUGINS:
            match = re.search(r'^- id: '+re.escape(name)+r'\n(?:(?!- id:).*(?:\n|$))*', result.stdout, re.M)
            self.assertIsNotNone(match, name)
            self.assertRegex(match.group(), r'(?m)^  disabled: true$')
        for name in ('tool-bash', 'tool-fs', 'dsh-ops', 'bili-native', 'bili-compaction-gate'):
            self.assertRegex(result.stdout, r'(?m)^- id: '+re.escape(name)+r'$')

if __name__ == '__main__': unittest.main()
