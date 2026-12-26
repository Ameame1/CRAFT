"""Check server launcher arguments without spawning vLLM."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ServerLauncherTests(unittest.TestCase):
    def test_yaml_defaults_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / 'print-args'
            python.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
            python.chmod(0o755)
            env = {'PATH': os.environ['PATH'], 'PYTHON': str(python)}
            cases = [
                ({}, []),
                ({'PORT': '8123', 'MODEL': ''}, ['--port', '8123']),
                ({'MODEL': '/custom model', 'CUDA_DEVICES': '1,2'},
                 ['--cuda-devices', '1,2', '--model', '/custom model']),
            ]
            for name in ('craft', 'judge'):
                script = ROOT / 'scripts' / 'server' / f'start_{name}.sh'
                for overrides, expected in cases:
                    with self.subTest(name=name, overrides=overrides):
                        output = subprocess.check_output([script], cwd=tmp, env={**env, **overrides})
                        self.assertEqual(output.decode().split('\0'), [f'src/{name}/server.py', *expected, ''])
