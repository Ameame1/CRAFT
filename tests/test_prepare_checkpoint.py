"""Exercise single-file and sharded releases with miniature local tensors."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from scripts import prepare_checkpoint as prep


class PrepareCheckpointTests(unittest.TestCase):
    def download(self, repo, filename, *, revision, local_dir):
        path = Path(local_dir) / filename
        self.assertRegex(revision, r"^[a-f0-9]{40}$")
        if repo == prep.WEIGHTS:
            self.assertEqual(revision, prep.REVISION)
            self.assertEqual(path.parent.name, self.name)
            save_file({path.stem: np.ones(2, dtype=np.float32)}, str(path))
        else:
            self.assertEqual(repo, f"Qwen/Qwen2.5-{self.name.split('_')[0]}-Instruct")
            self.assertIn(filename, prep.BASE_FILES)
            path.write_text('{"chat_template": "template"}', encoding="utf-8")
        return str(path)

    def test_all_releases(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(prep, "hf_hub_download", self.download):
            for size, count in prep.SHARDS.items():
                for version in range(1, 6):
                    self.name = f"{size}_v{version}"
                    with self.subTest(name=self.name):
                        path = prep.prepare(self.name, Path(tmp))
                        self.assertEqual(path.name, self.name)
                        self.assertEqual((path / "chat_template.jinja").read_text(), "template")
                        self.assertIn(f"CRAFT {size} v{version}", (path / "Notice").read_text())
                        self.assertTrue((path / "LICENSE").is_file())
                        config = json.loads((path / "config.json").read_text())
                        self.assertEqual(config["model_type"], "qwen2")
                        self.assertTrue((path / "generation_config.json").is_file())
                        tokenizer = json.loads((path / "tokenizer.json").read_text())
                        if version == 5 and size != "7B":
                            self.assertEqual(tokenizer["padding"]["direction"], "Left")
                            self.assertEqual(tokenizer["padding"]["pad_id"], 151643)
                        else:
                            self.assertNotIn("padding", tokenizer)
                        index = path / "model.safetensors.index.json"
                        if count == 1:
                            self.assertFalse(index.exists())
                            self.assertTrue((path / "model.safetensors").is_file())
                        else:
                            data = json.loads(index.read_text())
                            self.assertEqual(data["metadata"]["total_size"], count * 8)
                            self.assertEqual(data["weight_map"], {
                                p.stem: p.name for p in path.glob("*.safetensors")
                            })
                        with self.assertRaises(FileExistsError):
                            prep.prepare(self.name, Path(tmp))

    def test_reject_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = ["first.safetensors", "second.safetensors"]
            for filename in files:
                save_file({"duplicate": np.zeros(1)}, str(Path(tmp) / filename))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                prep.index_weights(Path(tmp), files)
            self.assertFalse((Path(tmp) / "model.safetensors.index.json").exists())
