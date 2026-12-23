"""Config resolution tests: env + config.toml (tomllib) + gateway.key file."""

import tempfile
import unittest
from pathlib import Path

from lean.config import load_config


class TestLoadConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults(self):
        cfg = load_config(env={}, config_home=self.home)
        self.assertEqual(cfg.base_url, "http://127.0.0.1:8791/v1")
        self.assertEqual(cfg.model, "uncensored-auto")
        self.assertEqual(cfg.protocol, "auto")  # M3: probe decides, text is the fallback
        self.assertEqual(cfg.window, 32768)
        self.assertEqual(cfg.api_key, "")

    def test_env_overrides(self):
        env = {
            "LEAN_BASE_URL": "http://127.0.0.1:9999/v1",
            "LEAN_MODEL": "other-model",
            "LEAN_WINDOW": "8192",
            "LEAN_API_KEY": "env-key",
        }
        cfg = load_config(env=env, config_home=self.home)
        self.assertEqual(cfg.base_url, "http://127.0.0.1:9999/v1")
        self.assertEqual(cfg.model, "other-model")
        self.assertEqual(cfg.window, 8192)
        self.assertEqual(cfg.api_key, "env-key")

    def test_toml_values(self):
        (self.home / "config.toml").write_text(
            '[gateway]\nbase_url = "http://toml.local/v1"\nmodel = "toml-model"\nwindow = 4096\n',
            encoding="utf-8",
        )
        cfg = load_config(env={}, config_home=self.home)
        self.assertEqual(cfg.base_url, "http://toml.local/v1")
        self.assertEqual(cfg.model, "toml-model")
        self.assertEqual(cfg.window, 4096)

    def test_env_beats_toml(self):
        (self.home / "config.toml").write_text(
            '[gateway]\nmodel = "toml-model"\n', encoding="utf-8"
        )
        cfg = load_config(env={"LEAN_MODEL": "env-model"}, config_home=self.home)
        self.assertEqual(cfg.model, "env-model")

    def test_overrides_beat_env(self):
        cfg = load_config(
            env={"LEAN_MODEL": "env-model"},
            overrides={"model": "flag-model"},
            config_home=self.home,
        )
        self.assertEqual(cfg.model, "flag-model")

    def test_key_file_used(self):
        (self.home / "gateway.key").write_text("file-secret\n", encoding="utf-8")
        cfg = load_config(env={}, config_home=self.home)
        self.assertEqual(cfg.api_key, "file-secret")

    def test_uncensored_router_key_file_used(self):
        home = self.home / "lean"
        home.mkdir()
        (self.home / "uncensored-router.key").write_text("router-secret\n", encoding="utf-8")
        cfg = load_config(env={}, config_home=home)
        self.assertEqual(cfg.api_key, "router-secret")

    def test_gateway_key_env_path_beats_lean_gateway_key(self):
        (self.home / "gateway.key").write_text("lean-key\n", encoding="utf-8")
        custom = self.home / "custom.key"
        custom.write_text("custom-secret\n", encoding="utf-8")
        cfg = load_config(env={"LEAN_GATEWAY_KEY": str(custom)}, config_home=self.home)
        self.assertEqual(cfg.api_key, "custom-secret")

    def test_env_key_beats_gateway_key_file(self):
        custom = self.home / "custom.key"
        custom.write_text("custom-secret\n", encoding="utf-8")
        cfg = load_config(
            env={"LEAN_API_KEY": "env-secret", "LEAN_GATEWAY_KEY": str(custom)},
            config_home=self.home,
        )
        self.assertEqual(cfg.api_key, "env-secret")

    def test_env_key_beats_key_file(self):
        (self.home / "gateway.key").write_text("file-secret\n", encoding="utf-8")
        cfg = load_config(env={"LEAN_API_KEY": "env-secret"}, config_home=self.home)
        self.assertEqual(cfg.api_key, "env-secret")

    def test_key_never_in_repr(self):
        cfg = load_config(env={"LEAN_API_KEY": "super-secret"}, config_home=self.home)
        self.assertNotIn("super-secret", repr(cfg))

    def test_bad_window_env_raises(self):
        with self.assertRaises(Exception) as cm:
            load_config(env={"LEAN_WINDOW": "banana"}, config_home=self.home)
        self.assertIn("LEAN_WINDOW", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
