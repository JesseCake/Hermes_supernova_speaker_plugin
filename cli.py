"""``hermes satellite ...``: one-command setup for a voice agent that serves Supernova satellites.

Run it under the profile that will talk to the speakers, e.g. ``voice satellite setup --voice
~/voices/me.onnx``. It writes the profile's config.yaml / .env through Hermes's own config writer,
the same files ``hermes config set`` writes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PLATFORM_KEY = "platforms.supernova_satellite"


def register_cli(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="satellite_command", required=False)
    p = subs.add_parser("setup", help="Configure this profile as the voice agent for the speakers")
    p.add_argument("--voice", default=None,
                   help="Piper voice: a path to your .onnx (its .onnx.json beside it) or a voice name. "
                        "Omit to keep the current TTS settings.")
    p.add_argument("--allow", default=None, metavar="IDS",
                   help="Only these satellite ids (comma separated). Default: every satellite on the LAN.")
    p.add_argument("--port", type=int, default=None, help="Listen port (default 10400)")
    p.add_argument("--whisper-model", default="base.en",
                   help="faster-whisper model for speech-to-text (default base.en)")
    p.add_argument("--keep-thinking", action="store_true",
                   help="Leave the model's reasoning setting alone (default: turn thinking off)")
    p.add_argument("--no-cuda", action="store_true", help="Run Piper on the CPU")
    subs.add_parser("disable", help="Stop this profile listening for satellites")
    parser.set_defaults(func=dispatch)


def dispatch(args: argparse.Namespace) -> int:
    cmd = getattr(args, "satellite_command", None)
    if cmd == "setup":
        return setup(args)
    if cmd == "disable":
        _set(f"{PLATFORM_KEY}.enabled", False)
        print("Satellite listener off. Restart the gateway to apply.")
        return 0
    print("usage: hermes satellite {setup,disable}  (see --help)")
    return 1


def _set(key: str, value) -> None:
    """Typed write (``"none"`` stays a string, unlike ``hermes config set``'s auto-coercion)."""
    if key.isupper():
        from hermes_cli.config_env_routing import save_env_setting

        save_env_setting(key, str(value))
        print(f"✓ {key}={value}  (.env)")
        return
    from hermes_cli.config_backend import write_config_key
    from hermes_constants import get_hermes_home

    write_config_key(get_hermes_home() / "config.yaml", key, value)
    print(f"✓ {key}: {value}")


def _resolve_voice(voice: str) -> str | None:
    """An existing .onnx path (absolute, ~ expanded) or a bare voice name; None if a path is wrong."""
    looks_like_path = os.sep in voice or voice.startswith("~") or voice.endswith(".onnx")
    if not looks_like_path:
        return voice
    path = Path(voice).expanduser().resolve()
    if path.suffix != ".onnx":
        print(f"✗ {path} is not an .onnx file.")
        return None
    if not path.is_file():
        print(f"✗ {path} does not exist.")
        return None
    if not path.with_name(path.name + ".json").is_file():
        print(f"⚠ {path.name}.json is not next to the voice; Piper needs it. Continuing anyway.")
    return str(path)


def setup(args: argparse.Namespace) -> int:
    voice = None
    if args.voice:
        voice = _resolve_voice(args.voice)
        if voice is None:
            return 1

    _set(f"{PLATFORM_KEY}.enabled", True)
    if args.port:
        _set(f"{PLATFORM_KEY}.extra.port", args.port)
    if args.allow:
        _set("SUPERNOVA_SATELLITE_ALLOWED_USERS", args.allow.replace(" ", ""))
        _set("SUPERNOVA_SATELLITE_ALLOW_ALL_USERS", "false")
    else:
        # The listener already refuses addresses outside the LAN (allowed_networks).
        _set("SUPERNOVA_SATELLITE_ALLOW_ALL_USERS", "true")

    if not args.keep_thinking:
        _set("agent.reasoning_effort", "none")
    _set("stt.provider", "local")
    _set("stt.local.model", args.whisper_model)
    if voice:
        _set("tts.provider", "piper")
        _set("tts.piper.voice", voice)
        _set("tts.piper.use_cuda", not args.no_cuda)
    _set("tts.streaming.provider", "satellite_sentences")
    # Plugin tools sit behind tool_search by default; the model should see end_conversation directly.
    _set("tools.tool_search.enabled", "off")
    # Keep the llama-server KV cache warm across wakes: without redaction the per-wake thread id lands
    # in the system prompt (a new prefix every wake), and model-written chat titles are a separate
    # small request that would evict a pinned slot.
    _set("privacy.redact_pii", True)
    _set("auxiliary.title_generation.model_upgrade_enabled", False)

    print()
    print("Satellite voice agent configured. Restart the gateway to apply; if this profile isn't served\n"
          "by it yet, run  hermes gateway migrate  so the one gateway serves it too.")
    if voice:
        try:
            import piper  # noqa: F401
        except ImportError:
            print("Piper isn't installed in Hermes yet: run  <profile> tools  → Voice & TTS → Piper.")
    return 0
