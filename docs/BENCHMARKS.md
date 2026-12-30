# Benchmarks

Run it yourself (about ten seconds on the Mac below):

```bash
python scripts/benchmark.py
```

## Result

Apple M3 Pro, 18 GB, macOS 26.7.5, Python 3.12.10, NumPy 2.3.5, 2026-12-30

| Work | Median of 15 | Slowest |
|---|---:|---:|
| Filter search (place, time of day), 10,000 clips | 10.5 ms | 14.3 ms |
| Word search, 10,000 clips, no embedding model | 20.8 ms | 21.7 ms |
| Compare one vector with 9,988 vectors of 768 numbers | 1.5 ms | 2.0 ms |
| Read a 60 s song: beats, bars, sections | 169.6 ms | 197.0 ms |
| Speech detector on 30 s of sound | 30.9 ms | 32.3 ms |

Beat times on the click track: 119 found, median error 1.0 ms, largest 2.0 ms.

## How to read this

- The catalog is 12 demo clips copied to 10,000 rows, with random unit vectors. Real catalogs have more varied text, so word search can behave differently.
- Meaning search also has to run the embedding model on your question. That is **not** in the table.
- The song is a click track at exactly 120 beats a minute. Real music is much harder, so this shows timing precision and not how often the beat is found.
- Times are the median of 15 runs after one warm-up run, on a Mac that was also in normal use.

## Not benchmarked

Description quality, speech accuracy and reading speed depend on the footage and the models. No reproducible public test set has been run for them, so no numbers are given.

One end-to-end check was done for release 1.3.0: three demo clips, one with a computer voice, were read with the real models in 50 seconds, including loading each model. All three got a fitting description, and the spoken sentence was written down correctly. That shows the parts work together. Three drawn clips say nothing about accuracy on real footage.
