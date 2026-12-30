# Security

## Reporting a problem

Please use **Security > Report a vulnerability** on GitHub, not a public issue. Only the latest release gets fixes.

## What is protected, and how

| Risk | Answer |
|---|---|
| Another device reaches the service | It listens on 127.0.0.1 only |
| A web page or another local user calls it | A random 256-bit key, compared in constant time, kept in a file only you can read |
| DNS rebinding | Requests with a `Host` other than 127.0.0.1 or localhost are refused |
| The model server is reachable | It uses a Unix socket inside a folder only you can open |
| A changed download | SHA-256 values are written in `scripts/fetch_assets.py`; a mismatch is deleted |
| A harmful model file | The speech detector is unpacked by a reader that knows only the names it needs and refuses all others |
| Command injection | Helper programs are started with argument lists, never through a shell |
| Private data in the repository | `.gitignore`, Gitleaks and `scripts/check_publish.sh` in CI |

## What is not protected

- A program already running as your user can read the key and the catalog. The catalog is not encrypted; use FileVault.
- Local builds are signed for one Mac only. They are not notarized and do not use the App Sandbox.
- Words found in footage could try to steer an AI assistant. They are labelled as data, but an assistant can still be fooled.
- Homebrew tools are not pinned by this project.
