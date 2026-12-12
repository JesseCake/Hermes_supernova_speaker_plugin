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
| Speaker identification (resemblyzer) | Voice ID with a newer, faster model (CAM++ via sherpa-onnx); enrol through the speakers with `voice satellite enroll NAME` |

Not ported yet (planned): Supernova's user registry / relay sessions.

## Install

Hermes runs on the Jetson, in its own agent (profile) for voice so it gets its own model slot,
history and memory, separate from day-to-day work. `voice` below is the command alias Hermes
creates for that profile (same as `hermes -p voice`); its home is `~/.hermes/profiles/voice`.

```bash
hermes profile create voice
git clone https://github.com/JesseCake/Hermes_supernova_speaker_plugin ~/hermes_supernova_satellite
mkdir -p ~/.hermes/profiles/voice/plugins
ln -s ~/hermes_supernova_satellite ~/.hermes/profiles/voice/plugins/supernova_satellite
voice plugins enable supernova-satellite      # installs numpy, onnxruntime and sherpa-onnx into Hermes' environment
voice satellite setup                          # asks for voice, speakers, slots, ...
hermes gateway migrate                         # one gateway serves both agents (see below)
voice satellite enroll YourName                # optional: voice ID (see "Voice ID" below)
```

Use an absolute path (or `~`) for the symlink target: a relative one is resolved from inside
`plugins/` and ends up broken. Link the repository folder itself (the one holding `plugin.yaml`).
The plugin's Python dependencies come from `pyproject.toml`; Hermes installs them into its own
environment, so there is nothing to `pip install` by hand. The voice ID model downloads itself on
first start.

The only thing left to configure by hand is the model (`voice model`, or `model:` in the
profile's config.yaml), pointed at the llama-server slot you keep for voice.

### Updating

```bash
cd ~/hermes_supernova_satellite && git pull
hermes gateway restart
```

On restart Hermes rebuilds its environment from every enabled plugin's `pyproject.toml`. If an
update adds a dependency that clashes with something Hermes itself pins, **Hermes switches the
plugin off** rather than break the gateway: the speakers then can't connect, and the voice
profile's config lists `supernova-satellite` under `plugins.disabled`. To check and fix:

```bash
voice plugins show supernova-satellite                 # "Status: disabled"?
grep -o '"message": "[^"]*supernova[^"]*' ~/.hermes/logs/update_receipts/latest.json   # why
voice plugins enable supernova-satellite               # once fixed: installs dependencies, re-enables
hermes gateway restart
```

`latest.json` is the most recent environment rebuild that had something to report, so after a fix
it can still show the old problem; `voice plugins show` gives the current status.

### `voice satellite setup`

Run it with no options and it asks for each choice, with a default you accept by pressing Enter:

```
Piper voice for the speakers:
  1) /home/you/.hermes/profiles/voice/piper-voices/myvoice.onnx
  2) keep current
  or type a path to an .onnx file
Choice [1]:
Which speakers may talk to it? Enter = every speaker on the LAN, or list ids (e.g. kitchen,lounge):
Turn thinking off for fast replies? (Y/n):
Whisper model for speech-to-text [base.en]:
Listen port [10400]:
llama-server slot for voice at http://jetson.lan:8080/v1 (n = don't pin) [1]:
Slot for your main agent, so it never uses the voice slot (n = leave it) [0]:
Slot for this agent's background calls (memory lookups, reviews, titles) [0]:
Write these settings? (Y/n):
```

Voices are listed from the profile's `piper-voices/` (and `voices/`), the main Hermes home's, and
Piper's download cache. Anything given as an option is not asked; `-y` asks nothing at all:

| Option | Default | What it does |
|---|---|---|
| `--voice PATH` | keep current TTS | Piper voice: your `.onnx` with its `.onnx.json` beside it, or a stock voice name |
| `--allow kitchen,lounge` | every satellite on the LAN | Only these satellite ids may talk |
| `--port N` | 10400 | Listen port |
| `--whisper-model` | `base.en` | faster-whisper model for speech-to-text |
| `--keep-thinking` | thinking off | Leave `agent.reasoning_effort` alone |
| `--slot N` | 1 | llama-server slot for the voice agent (`id_slot` on every request) |
| `--main-slot N` | 0 | llama-server slot for the main agent, written to `~/.hermes/config.yaml` |
| `--aux-slot N` | main slot, or 0 | llama-server slot for the voice agent's background calls (memory lookup, memory review, compression, titles); must differ from `--slot` |
| `--no-slot` | | Don't pin slots |
| `--no-cuda` | CUDA on | Run Piper on the CPU |
| `-y` | | Ask nothing |

Slots are pinned with a `providers:` entry matching each agent's `model.base_url`; an entry you
already wrote for that URL is updated rather than duplicated.

`voice satellite disable` turns the listener off again. Piper itself is installed once with
`voice tools` → Voice & TTS → Piper.

What it writes (you can also write this by hand):

```yaml
platforms:
  supernova_satellite:
    enabled: true
agent:
  reasoning_effort: none                # thinking off for fast first words
stt:
  provider: local                       # faster-whisper on the Jetson
  local:
    model: base.en
tts:
  provider: piper
  piper:
    voice: /home/you/voices/myvoice.onnx
    use_cuda: true
  streaming:
    provider: satellite_sentences       # speak each sentence as soon as it is generated
tools:
  tool_search:
    enabled: "off"                      # expose end_conversation directly; one less round trip
privacy:
  redact_pii: true                      # keeps the per-wake thread id out of the system prompt
auxiliary:
  title_generation:
    model_upgrade_enabled: false        # no separate title request to evict the voice slot
    extra_body: {id_slot: 0}            # with a slot chosen: every background task
  memory_query_rewrite:                 # (memory lookup each turn, background_review,
    extra_body: {id_slot: 0}            #  compression, curator, ...) goes to the aux slot
  # ...one entry per background task, except voice_chat
providers:
  llama-server-slot:                    # only with a slot chosen
    base_url: http://jetson.lan:8080/v1 # same as model.base_url
    extra_body: {id_slot: 1, cache_prompt: true}
```

and in `.env`: `SUPERNOVA_SATELLITE_ALLOW_ALL_USERS=true` (or `SUPERNOVA_SATELLITE_ALLOWED_USERS=...`).

### Optional tuning

Every listener setting has a default; override any of them under
`platforms.supernova_satellite.extra` or with an env var `SUPERNOVA_SATELLITE_<KEY>`:

```yaml
platforms:
  supernova_satellite:
    enabled: true
    extra:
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

### Tool cues

While a tool runs, the speaker says a short cue instead of going quiet: "Searching." for web
search, "Reading that page.", "Checking my notes." for memory and session search, "Working on it."
for terminal, code and files, "Setting that up." for cron, and so on. Each cue is said at most once
per turn, never over the answer, and it holds back the "Just a moment." notice. Change or silence
them per tool or toolset, or turn them off:

```yaml
platforms:
  supernova_satellite:
    extra:
      tool_cues:
        web: "Let me look that up."
        memory: ""            # silent
      # tool_cues: false      # no cues at all
```

`SUPERNOVA_SATELLITE_HOME_CHANNEL=kitchen` in `.env` picks the default speaker for cron jobs
with `deliver=supernova_satellite`.

One gateway serves every agent on the machine. If your main agent already runs a gateway, fold the
voice agent into it with `hermes gateway migrate` (run `--dry-run` first); the satellite listener
still binds its own port, and voice turns use the voice agent's model, settings and session
history. Tested with two profiles under one multiplexed gateway. One caveat there: settings that
Hermes reads straight from the process environment (e.g. `HERMES_LOCAL_STT_COMMAND`) come from the
default agent's `.env`, not the voice agent's; faster-whisper (`stt.provider: local`) needs none.

### Keeping it snappy

- **Context:** Hermes refuses models served with less than 64K context, so start llama-server with
  `-c 65536` or more.
- **Pin the slot:** add a `providers:` entry with the same `base_url` as `model:` and
  `extra_body: {id_slot: 1, cache_prompt: true}` to the voice agent (and `id_slot: 0` to the main
  agent). With `--parallel 2`, `-c` is split between slots, so each needs 64K or more.
- **Byte-stable prompt:** hybrid models (e.g. Qwen 3.5+/4 A3B) can't partially reuse a cache, so any
  change early in the prompt reprocesses all of it. `satellite setup` turns on `privacy.redact_pii`
  (drops the per-wake thread id from the system prompt) and turns off model-written chat titles
  (a separate small request that would evict the slot). The plugin also moves the volatile end of
  the system prompt (memory notes, skills index, date) into a context block at the top of the first
  user message and sorts the tools, so the system prompt and tools are identical on every wake (and every
  new web chat with the voice agent) even after a memory is saved. If they still change, the gateway log says
  `voice prompt prefix changed (system prompt|tool list)`.
- **Big tool results:** a tool that returns a lot (for example a smart-home "live context" dump of
  every entity) is processed like any other prompt text, at a few hundred tokens a second.
  Expose fewer entities, or leave that tool out of the voice agent.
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

### Voice ID

The plugin recognises who is speaking, so the agent knows it's talking to Jesse and not Dean.

**Enrol each person once**, through a speaker (so it learns their voice through the same
microphones it will hear them on):

```bash
voice satellite enroll Jesse              # then wake any speaker within 2 minutes
voice satellite enroll Dean --speaker kitchen
voice satellite enroll Jesse --add        # add more voiceprints, e.g. from another room's speaker
voice satellite voices                    # who is enrolled
voice satellite forget Dean
```

The speaker says "Hi Jesse, let's learn your voice" and asks them to talk naturally for about 20
seconds; the command shows progress and reports when it's done. Nothing said during enrolment
reaches the agent. No restart is needed: the next utterance is already identified. The gateway
must be running, since it owns the speakers.

**What happens on each utterance:** while Whisper transcribes, the plugin compares the voice with
everyone enrolled (about 70 ms on a Jetson CPU). A person is accepted only if their score is high
enough *and* clearly ahead of the next person; otherwise the speaker is unknown. Within one
conversation the answer is sticky: a short "yes" or "thanks" keeps whoever was recognised before,
and switching to someone else needs a clear match on a longer utterance. A recognised person's
message reaches the agent as `[Speaker: Jesse] what's on today?`. That tag is the only place the
person travels: Hermes refuses extra metadata on messages from adapters like this one, and the
speaker itself stays the conversation's user, so `SUPERNOVA_SATELLITE_ALLOWED_USERS` keeps listing
satellite ids. A memory provider that wants per-person memory reads the tag (supernova-memory does).

**Install:** nothing to do. `sherpa-onnx` is in `pyproject.toml`, so Hermes installs it with the
plugin; the model (30 MB, checksum-verified) is downloaded on first start into
`~/.cache/hermes-supernova-satellite/`. The requirement is deliberately loose (`sherpa-onnx>=1.12`):
Hermes pins its own version for wake-word support (1.13.8 at the time of writing), and a stricter
range would make Hermes disable the plugin (see "Updating").
After a restart the gateway log (`~/.hermes/profiles/voice/logs/agent.log`) says
`voice ID on, <who is enrolled> (<voiceprint folder>)`, and each utterance logs a line like
`speaker jesse (score 0.72, +0.35, 1.6s)`. Voiceprints live in the profile, in
`<profile home>/supernova_satellite/voices/<person>.json`.

**Tuning** (`platforms.supernova_satellite.extra.voice_id` in the voice profile's config.yaml):

```yaml
platforms:
  supernova_satellite:
    extra:
      voice_id:
        enabled: true        # false turns voice ID off
        threshold: 0.35      # minimum score to accept anyone
        margin: 0.08         # how far ahead of the next person they must be
        enrol_seconds: 20    # speech needed to finish an enrolment
        model_path: ""       # use this .onnx instead of the downloaded model
```

The defaults come from `scripts/eval_voiceid.py` on two people recorded through three satellites:
97% of 0.8–3 s clips identified, the rest left unknown, none given to the wrong person, no stranger
accepted. To check them on your own voices, record a few `<name>_<n>.wav` files per person
(16 kHz mono, ideally through different speakers) and run
`python scripts/eval_voiceid.py ~/recordings --stranger someone_else.wav`.

## Tests

Run them in a separate virtual environment (not Hermes' own):

```bash
python3 -m venv ~/venvs/satellite-tests
~/venvs/satellite-tests/bin/pip install numpy onnxruntime sherpa-onnx pytest
~/venvs/satellite-tests/bin/python -m pytest ~/hermes_supernova_satellite/tests
```

`tests/test_voiceid.py` covers the voiceprint store, matching, sticky identification and the
enrolment hand-off. Given recordings and a model it also runs enrolment and identification end to
end through the real satellite server over TCP, with a simulated satellite streaming the audio
(see the top of the file for `VOICEID_TEST_AUDIO`, `VOICEID_TEST_MODEL` and `VOICEID_TEST_VAD`).

## Layout

| File | What |
| --- | --- |
| `protocol.py` | Frame codec (`<4sI` tag + length), HELO parsing |
| `server.py` | TCP server, endpoint registry, turn-taking state machine (no Hermes imports) |
| `endpointing.py`, `vad.py` | Silero VAD and utterance endpointing |
| `audio.py` | Resampling and decoding to 16 kHz int16 |
| `adapter.py` | The Hermes `BasePlatformAdapter` |
| `tts_stream.py` | `satellite_sentences`: sentence-at-a-time speech for non-streaming TTS providers |
| `tools.py` | `end_conversation`; also hangs up when the model writes the call as text (`<end_conversation>`) |
| `cues.py` | short spoken cues while tools run |
| `prefix.py` | keeps the system prompt and tool list byte-identical across wakes |
| `guard.py` | forces the turn after a hang-up to be silent; no hang-up after a question |
| `spoken.py` | strips model reasoning from anything spoken |
| `voiceid.py` | voice ID: model download, voiceprint store, matching, enrolment |
| `enrol.py` | hand-off between `satellite enroll` and the gateway (request/status files) |
| `cli.py` | `hermes satellite setup` / `disable` / `enroll` / `voices` / `forget` |
| `scripts/eval_voiceid.py` | tune voice ID thresholds on your own recordings |
| `tests/test_voiceid.py` | voice ID tests, including an end-to-end run over TCP |
