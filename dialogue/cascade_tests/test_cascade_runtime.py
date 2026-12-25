import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cascade_runtime import configure, tts_environment, validate
from hd_lia import generator_state, load_generator


class CascadeRuntimeTests(unittest.TestCase):
    def test_local_default_and_provider_switch(self):
        env = {"PIPECAT_LLM_BASE_URL": "http://localhost:8100/v1", "MOTION_GPU": "1"}
        configure(env, Path("/models"))
        self.assertEqual(env["OPENVA_START_TTS"], "1")
        self.assertEqual(env["VOXCPM2_OFFICIAL_DEVICE"], "cuda:1")
        self.assertEqual(env["PIPECAT_ASR_DEVICE"], "cpu")
        self.assertEqual(env["ENGINE_LISTENER_AUDIO"], "1")
        self.assertNotIn("PIPECAT_LLM_ENABLE_THINKING", env)
        with self.assertRaisesRegex(ValueError, "setup_cascade"):
            validate(env, True)

    def test_external_tts_skips_local_weights(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for filename in ("config.yaml", "model.pt", "am.mvn", "tokens.json"):
                (root / filename).touch()
            env = dict(PIPECAT_ASR_MODEL=folder, PIPECAT_TTS_BRIDGE_URI="ws://127.0.0.1:8770")
            configure(env, root)
            self.assertEqual(env["OPENVA_START_TTS"], "0")
            validate(env, True)
            with self.assertRaisesRegex(ValueError, "LLM_BASE_URL"):
                validate(env, False)
            env["PIPECAT_LLM_BASE_URL"] = "https://example.com/v1"
            validate(env, False)
            env["OPENVA_HD_LIA_CKPT"] = str(root / "missing.pt")
            with self.assertRaisesRegex(ValueError, "OPENVA_HD_LIA"):
                validate(env, True)

    def test_tts_does_not_receive_api_keys(self):
        names = ("OPENAI_API_KEY", "GPT_LIVE_API_KEY", "PIPECAT_LLM_API_KEY")
        with patch.dict(os.environ, {k: "placeholder" for k in names}):
            self.assertFalse(set(names).intersection(tts_environment()))

    def test_generator_only_strict_load(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            torch.save({"generator": {"a": torch.tensor(1)}}, path)
            with self.assertRaisesRegex(ValueError, "227"):
                generator_state(path)
            model = torch.nn.Module()
            for n in range(227):
                model.register_buffer(f"buf{n}", torch.zeros(1))
            sd = {name: torch.ones(1) for name in model.state_dict()}
            torch.save({"generator": sd}, path)
            load_generator(model, path)
            self.assertEqual(model.buf226.item(), 1)
            sd["wrong_key"] = sd.pop("buf226")
            torch.save(sd, path)
            with self.assertRaises(RuntimeError):
                load_generator(model, path)
