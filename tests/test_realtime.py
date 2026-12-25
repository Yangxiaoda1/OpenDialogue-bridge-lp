"""Launcher checks that don't need a GPU, API key or downloaded weights."""

import unittest

from realtime import HOST, MODES, settings


class RealtimeTests(unittest.TestCase):
    def test_mode_defaults(self):
        original, joint = settings("1"), settings("2")
        self.assertEqual(original["OPENVA_BRIDGE_LP"], "0")
        self.assertEqual(original["OPENVA_RGLA"], "0")
        self.assertEqual(joint["OPENVA_BRIDGE_LP"], "1")
        self.assertEqual(joint["OPENVA_RGLA"], "1")
        self.assertEqual(joint["ENGINE_LISTENER_AUDIO"], "1")
        self.assertEqual(joint["DYSTREAM_FOLD_EMA"], "1")

    def test_listener_override_keeps_renderer(self):
        for mode in MODES:
            enabled = settings(mode, True)
            disabled = settings(mode, False)
            self.assertEqual(enabled.pop("OPENVA_RGLA"), "1")
            self.assertEqual(disabled.pop("OPENVA_RGLA"), "0")
            self.assertEqual(enabled, disabled)

    def test_cascade_uses_lia_and_listener(self):
        self.assertIn("3", MODES)
        cfg = settings("3")
        self.assertEqual(cfg["OPENVA_MODE"], "3")
        self.assertEqual(cfg["OPENVA_BRIDGE_LP"], "0")
        self.assertEqual(cfg["OPENVA_RGLA"], "1")
        self.assertEqual(cfg["ENGINE_LISTENER_AUDIO"], "1")
        with self.assertRaises(ValueError):
            settings("4")

    def test_bundled_assets(self):
        for relative in (
            "app.py",
            "cascade_runtime.py",
            "pipecat_dystream/mse_session.py",
            "voice_service/voxcpm2_server.py",
            "configs/infra_20786.env.example",
            "gptlive_webrtc_server.py",
            "weights-manifest.json",
            "tools/visualization_0416/configs/audio_head_animator.yaml",
            "tools/visualization_0416/configs/head_animator_best_0506.yaml",
            "tools/visualization_0416/utils/face_landmarker.task",
            "static/gptlive_webrtc.html",
            "research/listener/step1500/openva1500/adapter.py",
        ):
            self.assertTrue((HOST / relative).is_file(), relative)
