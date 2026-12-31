# Fieldnotes

**A private, searchable catalog of your own photos and videos. Every AI model runs on your Mac.**

Fieldnotes looks at your footage, describes it, writes down what is said, and lets you search it in plain words. It can also build a rough cut that follows a song and hand it to DaVinci Resolve. AI assistants can use the catalog through a local [MCP](https://modelcontextprotocol.io) server.

![Searching the demo catalog for "sunset over the hills"](docs/images/search.png)

*Every picture on this page shows computer-drawn demo footage. No real photo, person or place is used.*

## What it does

| | |
|---|---|
| **Reads** | Apple Photos, folders and external drives. Only new or changed items are read again. |
| **Understands** | Scene descriptions (Qwen3.5-4B), speech (Whisper large-v3), sound types, camera movement, sharpness and light (Apple Vision and SoundAnalysis), places and sun position (offline). |
| **Searches** | Exact filters, words and meaning, merged into one ranked list. |
| **Checks itself** | Speech that looks made up by the model is marked and kept out of normal results, with the reason saved. |
| **Edits to music** | Finds beats, bars, sections and peaks, then matches cuts and visual moments to them. Every version is kept. |
| **Hands over** | A timeline file, the original clips and markers for DaVinci Resolve. |
| **Works with assistants** | 20 MCP tools over stdin/stdout. Searches open the catalog read-only. |

![A 30-second demo edit that changes shot on the song's climax](docs/images/music-video.png)

## How it fits together

```mermaid
flowchart LR
  subgraph Mac["Your Mac"]
    UI["SwiftUI app"] -- "HTTP on 127.0.0.1<br/>key + Host check" --> S["Python service"]
    S -- "JSON lines over a pipe" --> W["Swift worker<br/>PhotoKit, Vision, SoundAnalysis"]
    S -- "private Unix socket" --> L["llama.cpp<br/>vision and embeddings"]
    S --> H["whisper.cpp<br/>speech"]
    S <--> D[("SQLite<br/>FTS5 + vectors")]
    M["MCP server"] -- "read-only" --> D
    M -- "same local HTTP" --> S
  end
  A["AI assistant"] -- "stdin/stdout" --> M
  S --> R["Timeline for DaVinci Resolve"]
```

More detail, including the reading pipeline: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology

Swift 5 (SwiftUI, PhotoKit, Vision, SoundAnalysis, Accelerate) · Python 3.12 with NumPy as its only package · SQLite FTS5 · llama.cpp · whisper.cpp · FFmpeg · ExifTool · Model Context Protocol · GitHub Actions

## Install

### What you need

| | |
|---|---|
| **Mac** | Apple silicon (M1 or newer), macOS 15 or newer. Windows and Intel Macs do not work. |
| **Memory** | Developed on an M3 Pro with 18 GB. Other sizes are untested. |
| **Free disk space** | About 7 GB for the models, plus room for your catalog. |

**Using an AI helper?** Ask it to read [AGENTS.md](AGENTS.md) first. It lists the setup, the commands and the rules in one short page.

### Steps

Run these in order, in the same Terminal window.

**1. Apple's command line tools.** Skip this if you have them.

```bash
xcode-select --install
```

**2. Homebrew.** Follow [brew.sh](https://brew.sh), including the "Next steps" it prints at the end. Then:

```bash
brew install python@3.12 ffmpeg exiftool llama.cpp whisper.cpp
```

**3. Get the code.**

```bash
git clone https://github.com/khanflictz/fieldnotes-ai.git && cd fieldnotes-ai
```

**4. Set up Python.** Homebrew's Python has no NumPy, so the scripts need a virtual environment.

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

**5. Download the AI models.** This is the big one, about 7 GB. To only try the demo below, leave out `--models`; then it is about 17 MB.

```bash
python scripts/fetch_assets.py --models
```

**6. Build and install the app.**

```bash
./build.sh && ./install.sh
```

**7. Open it.** It is in the Applications folder inside your home folder.

```bash
open ~/Applications/"Fieldnotes AI.app"
```

Every download is checked against a SHA-256 in the script. The app is signed for your own Mac only; it is not notarized by Apple.

### If something goes wrong

| Message | What to do |
|---|---|
| `numpy is missing`, or `python: command not found` | You are in a new Terminal window. Go to the project folder and run `source .venv/bin/activate`. |
| `assets/... is missing` | Run step 5 again, then step 6. |
| `Run ./build.sh first.` | Run step 6 again. |
| `... is not empty. Choose a new folder.` | Give the demo another folder name. |

**Update:** run `git pull`, then steps 4 to 6 again.

**Remove:** delete the app and `~/Library/Application Support/FieldnotesAI` (catalog, models and settings). Your photos and videos stay where they are.

### Try it without your own footage

This needs no AI models, only steps 1 to 6:

```bash
python scripts/demo_catalog.py /tmp/fieldnotes-demo
```

```bash
"build/Fieldnotes AI.app/Contents/MacOS/Fieldnotes" --test-data /tmp/fieldnotes-demo
```

### Connect an assistant

See [docs/ASSISTANTS.md](docs/ASSISTANTS.md). The catalog stays on your Mac, but the search results an assistant asks for do go to the company that runs it.

## Privacy and security

- Models run locally. There is no account, telemetry or cloud API.
- The network is used for two things while reading: macOS fetches originals that are only in iCloud (this can be turned off), and if that fails the app checks whether `www.icloud.com` can be reached.
- The local service listens on `127.0.0.1` only, needs a random key, and refuses requests with a foreign `Host` header, which blocks DNS rebinding. The model server uses a Unix socket in a folder only you can open.
- Files are created readable by you alone.

Threat model and how to report a problem: [SECURITY.md](SECURITY.md).

## Tests and checks

```bash
pip install -r requirements-dev.txt
```

```bash
for t in catalog finish guard music speech; do python -m unittest tests/test_$t.py; done
```

The 78 tests make their own pictures, sounds and clips. The music tests need the built app: set `FIELDNOTES_WORKER` to `build/Fieldnotes AI.app/Contents/MacOS/Fieldnotes`. Measured line coverage is 66%, and that number leaves out the web service, which the tests run as a separate process.

CI runs Ruff, Bandit, pip-audit, Gitleaks and a script that refuses models, media, databases and personal paths. Actions are pinned to commits. CodeQL scans the Python code, and a macOS job builds the app and runs every test.

Speed without models, on made-up data: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Choices worth explaining

- **SQLite instead of a vector database.** Comparing a query with 10,000 vectors takes under 2 ms in NumPy, so another service would add work and no speed.
- **One heavy model at a time.** Vision, speech and embedding models are loaded for a batch and then unloaded, behind a file lock shared with [local-audio-transcriber](https://github.com/khanflictz/local-audio-transcriber). This is what makes it fit in 18 GB.
- **Cheap measurements first.** Swift measures movement, light and sound before a model is asked anything, so the model gets a few good frames and not whole videos.
- **Evidence over wording.** Whisper can invent lines in noise. Each line is judged by a separate speech detector, model confidence, language certainty, speaking rate and repetition.
- **No PyTorch.** The Silero speech detector is re-implemented in about 70 lines of NumPy, which avoids a very large dependency.
- **Versioned steps.** Each reading step has a version number. Raising one redoes only that step.
- **Stops cleanly.** A long read slows down when the Mac is hot, waits when it is very hot, unplugged, offline or low on disk, and then carries on.

## Limits

- Descriptions come from a few still frames, so short actions can be missed or misread. Moods and "cinematic" scores are guesses.
- Speech in noisy places is unreliable, and more so in languages Whisper knows less well.
- Place names use a private macOS file, which Apple may change. If it is missing, only countries and your own `places.csv` are used.
- The DaVinci Resolve colour script was tested on the free version 19.1. The saved node file in this repository was edited to remove a personal path and has not been tested again since.
- The Homebrew versions of llama.cpp and whisper.cpp have not been tested with this release. The end-to-end check used separately built copies.
- macOS only. Linux CI covers only the parts that do not need Apple frameworks.

## Licence

[MIT](LICENSE). Models, tools and data have their own licences: [THIRD_PARTY.md](THIRD_PARTY.md).
