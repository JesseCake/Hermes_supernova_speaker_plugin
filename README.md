# Supernova satellites for Hermes

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) platform plugin that runs the
[Supernova](https://github.com/JesseCake/supernova) satellite voice server, so the existing
smart speakers talk to Hermes with **no firmware or client changes**:

- [supernova_satellite_linux](https://github.com/JesseCake/supernova_satellite_linux) (Pi / Linux, wake word)
- [supernova-satellite-m5atomecho](https://github.com/JesseCake/supernova-satellite-m5atomecho) (M5 Atom Echo, button)

Point a satellite's `voice_server.host` (or `config.h` server host) at the machine running Hermes, port 10400.

## What it does

| Supernova behaviour | In Hermes |
| --- | --- |
| Persistent TCP connection, `HELO` registration | Each satellite is a Hermes chat; `chat_id` = its HELO `id` |
| Wake word / button → "I'm here" → listen | Same. Every wake is a fresh Hermes session (one per wake, visible in the session list) |
| Silero VAD, 0.7 s silence endpointing, 1 s lookback | Same, ported (`endpointing.py`, `vad.py`) |
| Whisper on the server | Hermes STT (`stt.provider`, local faster-whisper by default) |
| Piper, spoken sentence by sentence as the LLM streams | Hermes TTS (`tts.provider`, e.g. `piper`) via the `satellite_sentences` streamer |
| "Just a moment" when the first token is slow | Same, plus a periodic "Still working on it" during long tool runs |
| `hangup` tool → `CLOS` | `end_conversation` tool (only offered on this platform) |
| "finish conversation" phrase, `BYE0` button, 30 s idle | Same |
| `INT0` barge-in | Drops queued speech and interrupts the Hermes turn |
| Server-initiated `CALL` with an announcement | Anything Hermes delivers to a speaker outside a conversation (cron `deliver=`, `send_message`) is announced via `CALL`; replying continues the conversation |

Not ported yet (planned): speaker identification (resemblyzer) and Supernova's user registry /
relay sessions.

## Install

Hermes runs on the Jetson, in its own agent (profile) for voice so it gets its own model slot,
history and memory, separate from day-to-day work.

```bash
hermes profile create voice
git clone https://github.com/JesseCake/hermes-supernova-satellite ~/src/hermes-supernova-satellite
ln -s ~/src/hermes-supernova-satellite/supernova_satellite ~/.hermes/profiles/voice/plugins/supernova_satellite
voice plugins enable supernova-satellite     # installs numpy + onnxruntime into Hermes' environment
```

(`voice` is the command alias Hermes creates for the profile, same as `hermes -p voice`; its home is `~/.hermes/profiles/voice`.)

Hermes runs gateways from its own managed Python environment, so the plugin's dependencies come
from `supernova_satellite/pyproject.toml` and are installed by `plugins enable`. Installing
numpy into some other venv is not enough.

## Configure the voice agent

`~/.hermes/profiles/voice/config.yaml` (relevant parts):

```yaml
model:
  provider: custom
  base_url: http://127.0.0.1:8080/v1   # llama-server; see "Keeping it snappy"
  default: your-model
agent:
  reasoning_effort: none                # thinking off for fast first words

plugins:
  enabled: [supernova-satellite]

stt:
  provider: local                       # faster-whisper on the Jetson
  local:
    model: base.en

tts:
  provider: piper
  piper:
    voice: en_GB-alba-medium            # or a path to your Supernova .onnx voice
    use_cuda: true
  streaming:
    provider: satellite_sentences       # speak each sentence as soon as it is generated

tools:
  tool_search:
    enabled: "off"                      # expose end_conversation directly; one less round trip

gateway:
  platforms:
    supernova_satellite:
      enabled: true
      extra:
        port: 10400
        # everything below is optional; these are the defaults
        greeting: "I'm here"
        silence_s: 0.7
        vad_threshold: 0.5
        idle_timeout_s: 30
        slow_notice_s: 6
        keepalive_s: 40
        turn_timeout_s: 180
        close_phrase: "finish conversation"
        allowed_networks: "127.0.0.0/8,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,::1/128,fc00::/7,fe80::/10"
        # vad_model_path: ~/.cache/whisper-live/silero_vad.onnx   (reused automatically if present)
```

`~/.hermes/profiles/voice/.env`:

```bash
# Which satellites may talk to the agent (their HELO ids), or allow every satellite on the LAN:
SUPERNOVA_SATELLITE_ALLOWED_USERS=kitchen,lounge
# SUPERNOVA_SATELLITE_ALLOW_ALL_USERS=true

# Default speaker for cron jobs with deliver=supernova_satellite
SUPERNOVA_SATELLITE_HOME_CHANNEL=kitchen
```

Every `extra` key also has an env form: `SUPERNOVA_SATELLITE_<KEY>` (e.g. `SUPERNOVA_SATELLITE_PORT`).

Then run the voice agent's gateway: `voice gateway install && voice gateway start` (or
`voice gateway run` in the foreground). Because this plugin binds its own TCP port, the voice agent
runs its own gateway rather than being folded into a multiplexed one; set
`gateway.multiplex_profiles: false` in the default agent's config to silence the warning about it.

### Keeping it snappy

- **Context:** Hermes refuses models served with less than 64K context, so start llama-server with
  `-c 65536` or more.
- **KV cache:** give voice its own slot so a long work session never evicts the voice prompt.
  Either run llama-server with `--parallel 2` (requests land on the slot whose cached prompt matches
  best), or run a second llama-server on another port for the voice agent.
- **Tools:** fewer tools = shorter prompt = faster first token. Trim the voice agent with
  `hermes -p voice tools` or `platform_toolsets.supernova_satellite` in its config.

### Announcements

Anything Hermes delivers to a speaker outside a conversation is spoken via `CALL`:

```bash
voice cron create "0 7 * * *" "Give me a 2-sentence weather summary for today" \
  --deliver supernova_satellite:kitchen --no-wrap-response
```

If the speaker is mid-conversation, the announcement waits until it hangs up. Delivery needs the
voice gateway to be running (the satellites are connected to it); `hermes send` from a separate
process can't reach them.

## Tests

```bash
pip install numpy onnxruntime pytest pytest-asyncio
pytest                      # protocol, audio, endpointing and the full satellite state machine
```

`scripts/fake_satellite.py` speaks the protocol from the command line, against a real Hermes:

```bash
python scripts/fake_satellite.py --host jetson.lan --port 10400 --id test --wav question.wav --save-replies out/
python scripts/fake_satellite.py --host jetson.lan --id test --idle      # wait for announcements
```

## Layout

| File | What |
| --- | --- |
| `supernova_satellite/protocol.py` | Frame codec (`<4sI` tag + length), HELO parsing |
| `supernova_satellite/server.py` | TCP server, endpoint registry, turn-taking state machine (no Hermes imports) |
| `supernova_satellite/endpointing.py`, `vad.py` | Silero VAD and utterance endpointing |
| `supernova_satellite/audio.py` | Resampling and decoding to 16 kHz int16 |
| `supernova_satellite/adapter.py` | The Hermes `BasePlatformAdapter` |
| `supernova_satellite/tts_stream.py` | `satellite_sentences`: sentence-at-a-time speech for non-streaming TTS providers |
| `supernova_satellite/tools.py` | `end_conversation` |
