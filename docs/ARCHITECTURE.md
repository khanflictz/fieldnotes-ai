# Architecture

## Processes

| Process | Job | Talks through |
|---|---|---|
| `Fieldnotes` (Swift) | Window. Starts and stops the service. | HTTP on 127.0.0.1 |
| `server.py` | Local API, background jobs, the reading pipeline | |
| `Fieldnotes --worker` (Swift) | PhotoKit, Vision, SoundAnalysis, motion | One JSON line per request and answer, over a pipe |
| `llama-server` | Descriptions and embeddings | Unix socket in a private folder |
| `whisper-cli` | Speech | Started per batch |
| `mcp_server.py` | Tools for assistants | JSON-RPC on stdin/stdout |

The service quits by itself if the window disappears. Apple frameworks live in a separate worker so that a crash in media decoding does not take the service down.

## Reading

```mermaid
flowchart TD
  A[Find items and compare change keys] --> B[Dates, GPS, camera, place, sun]
  B --> C[Worker: frames, motion, sharpness, faces, sounds]
  C --> D{Talking?}
  D -- yes --> E[Whisper on those parts only]
  E --> F[Judge each line by evidence]
  D -- no --> G
  F --> G[Describe a few small frames]
  G --> H[Moments, scores, outings]
  H --> I[Embeddings and word index]
  I --> J[(SQLite)]
```

Work is done in batches. Each finished step is saved with its version number, so a pause or crash loses at most the batch in hand. Temporary originals are deleted after each batch and kept under a size limit.

## Search

`search.py` turns a sentence into filters plus words. Three signals are combined: SQL filters, BM25 from SQLite FTS5, and similarity between embeddings stored as 16-bit floats. The two ranked lists are merged by rank, so their different scales do not matter. If the embedding model is missing, search still works on words and says so.

Clips that have only basic facts stay in the results, lower down and marked, so missing knowledge is not shown as "no match".

## Music edits

1. `music.py` finds beats, bars, sections, builds, pauses and peaks with NumPy.
2. `anchors.py` reads shortlisted clips closely, to find when something appears or movement starts, peaks or settles.
3. `sequence.py` picks clips, places visual moments on musical ones and explains each choice. It works in seconds; frames are calculated only at export, from absolute times, so rounding cannot add up.
4. `resolve.py` copies the chosen originals and writes a timeline (Final Cut Pro 7 XML) and markers.

If no clip has a clear enough moment for a peak, the result says so instead of claiming a match.

## Files

| Path | What |
|---|---|
| `app/` | SwiftUI window and worker |
| `engine/` | Service, pipeline, models, search, music, MCP |
| `resolve/` | Optional colour helper that runs inside DaVinci Resolve |
| `scripts/` | Downloads with checksums, demo catalog, benchmark, publish check |
| `~/Library/Application Support/FieldnotesAI` | Catalog, models, key, backups. Never in this repository. |

## Settings

Most settings are in the window. For development: `FIELDNOTES_DATA` (data folder), `FIELDNOTES_PORT` (default 8775) and `FIELDNOTES_WORKER` (path of the worker). To add precise town names, copy `config/places.example.csv` to `places.csv` in the data folder.
