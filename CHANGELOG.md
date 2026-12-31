# Changelog

Based on [Keep a Changelog](https://keepachangelog.com). Versions follow [Semantic Versioning](https://semver.org).

## 1.3.1 - 2026-12-31

### Fixed
- The media helper could stop answering on Macs with few cores (seen on a 3-core virtual Mac): blocked requests filled Swift's thread pool while Vision was waiting for a thread. Requests now run on threads of their own.

## 1.3.0 - 2026-12-30

First public source release. Versions 1.0 to 1.2 were private.

### Added
- Demo catalog, tests and benchmark that use only computer-made footage and sound.
- Pinned downloads with SHA-256 checks.
- Conversion of the Silero speech detector without PyTorch.
- Tests for speech checking.
- CI with linting, security scans, dependency audit, secret scan and a publish check.
- Optional `places.csv` for your own town names.

### Changed
- Own app name, bundle id, port and data folder, so it can sit beside a private build.
- Date limits are off by default.

### Removed
- Import from a private older index.

## Before the public release

- **1.2**: edits that follow a song, exact visual moments, versions of every edit, Resolve timelines.
- **1.1**: moments, outings, sound search, checked speech, closer looks.
- **1.0**: catalog, search, MCP server, Resolve hand-over.
