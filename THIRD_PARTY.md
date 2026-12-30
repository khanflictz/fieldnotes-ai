# Third-party software, models and data

None of these are stored in this repository. `build.sh` puts NumPy, the converted speech detector and the country shapes into the app. Anyone who shares a built app must include the matching licence texts.

| What | Used for | Licence | How it gets here |
|---|---|---|---|
| [NumPy](https://numpy.org) 2.3.5 | Numbers, vectors, audio | BSD-3-Clause, plus bundled libraries' own licences | pip, into the app |
| [Silero VAD](https://github.com/snakers4/silero-vad) 6.3 | Speech detector weights | MIT | Pinned download, converted |
| [geo-countries](https://github.com/datasets/geo-countries), from Natural Earth | Country shapes | PDDL 1.0; the source data is in the public domain | Pinned download |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [GGUF by Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | Descriptions, translation | Apache-2.0 | Pinned download |
| [Whisper large-v3](https://huggingface.co/ggerganov/whisper.cpp), GGML | Speech | MIT | Pinned download |
| [nomic-embed-text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | Meaning search | Apache-2.0 | Pinned download |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Runs Qwen and nomic | MIT | You install it |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Runs Whisper | MIT | You install it |
| [FFmpeg](https://ffmpeg.org) | Audio and video | GPL-3.0-or-later as built by Homebrew (LGPL-2.1-or-later in other builds) | You install it; started as a separate program |
| [ExifTool](https://exiftool.org) | Metadata | Artistic-1.0-Perl or GPL-1.0-or-later | You install it; started as a separate program |

Development only: Ruff (MIT), Bandit (Apache-2.0), pip-audit (Apache-2.0), coverage.py (Apache-2.0), Gitleaks (MIT).

Model licences were read from the model pages on Hugging Face, and the Silero, llama.cpp, whisper.cpp, geo-countries and NumPy licences from the projects themselves, on 2026-12-30. FFmpeg and ExifTool are as listed by Homebrew. The development tools are stated from general knowledge of those projects. This list is not legal advice.

DaVinci Resolve, Final Cut Pro, Apple Photos and macOS are trademarks of their owners. This project is not connected to them.
