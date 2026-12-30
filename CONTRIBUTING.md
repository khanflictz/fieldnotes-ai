# Contributing

1. Set up the project as in the README, then `pip install -r requirements-dev.txt`.
2. Before a pull request, run `ruff check . && ruff format --check .`, `bandit -q -c bandit.yaml -r engine resolve scripts`, the tests and `scripts/check_publish.sh`.
3. Format Swift with `swift format -i --configuration .swift-format app/*.swift`.
4. Never add real photos, videos, recordings, transcripts, catalogs or model files. Tests must make their own data.
5. If a change alters what a reading step saves, raise that step's number in `core.VERSIONS`.
6. Report measurements with the machine, the data and the method. Say what was not measured.
