"""Paths, settings and the catalog database."""

import json
import os
import secrets
import shutil
import sqlite3
import threading
import time
import urllib.parse
from pathlib import Path

HOME = Path.home()
DATA = Path(os.environ.get("FIELDNOTES_DATA", HOME / "Library/Application Support/FieldnotesAI"))
HERE = Path(__file__).resolve().parent
RES = HERE.parent  # Contents/Resources inside the app
WORKER = Path(os.environ.get("FIELDNOTES_WORKER", RES.parent / "MacOS/Fieldnotes"))
DB, TMP, MODELS, TOKEN = DATA / "catalog.sqlite", DATA / "tmp", DATA / "Models", DATA / "api-token"
os.umask(0o077)

# Raise a number to have that step, and only that step, redone on the next update.
# native = pictures and movement, sound = sound types, speech = words, caption = descriptions, embed = meaning search.
VERSIONS = dict(native=2, sound=2, speech=2, caption=2, embed=2)
LAYOUT = 2  # database layout, kept in PRAGMA user_version
DEFAULTS = dict(
    date_from="2000-01-01",
    date_to="2099-12-31",
    limit_dates=False,
    only_country="",
    include_photos=False,
    use_icloud=True,
    batch=24,
    temp_limit_gb=5,
    min_free_gb=12,
    port=8775,
    projects_dir=str(HOME / "Movies/Fieldnotes AI Projects"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY, kind TEXT, name TEXT, path TEXT UNIQUE, volume TEXT, online INTEGER DEFAULT 1, last_scan REAL);
CREATE TABLE IF NOT EXISTS assets(
 id INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL, source_id INTEGER REFERENCES sources(id), ref TEXT, filename TEXT, kind TEXT,
 change_key TEXT, fingerprint TEXT, created REAL, day TEXT, lat REAL, lon REAL, alt REAL, country TEXT, place TEXT, sun REAL,
 duration REAL, width INTEGER, height INTEGER, fps REAL, camera TEXT, lens TEXT, codec TEXT, bitrate INTEGER, color TEXT,
 meta TEXT DEFAULT '{}', audio TEXT, favorite INTEGER DEFAULT 0, screenshot INTEGER DEFAULT 0, missing INTEGER DEFAULT 0,
 native_v INTEGER DEFAULT 0, speech_v INTEGER DEFAULT 0, caption_v INTEGER DEFAULT 0, embed_v INTEGER DEFAULT 0,
 attempts INTEGER DEFAULT 0, error TEXT, updated REAL);
CREATE INDEX IF NOT EXISTS a_day ON assets(created);
CREATE INDEX IF NOT EXISTS a_todo ON assets(missing, screenshot, embed_v);
CREATE INDEX IF NOT EXISTS a_print ON assets(fingerprint);
CREATE TABLE IF NOT EXISTS segments(
 id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE, idx INTEGER, start REAL, end REAL, basic INTEGER DEFAULT 0,
 description TEXT DEFAULT '', setting TEXT, environment TEXT, daytime TEXT, weather TEXT, light TEXT, shot TEXT, composition TEXT, activity TEXT,
 expression TEXT, landmark TEXT, tags TEXT DEFAULT '[]', moods TEXT DEFAULT '[]', labels TEXT DEFAULT '{}', text_seen TEXT DEFAULT '', colors TEXT DEFAULT '[]',
 people INTEGER DEFAULT 0, faces INTEGER DEFAULT 0, motion TEXT, speed REAL, shake REAL, sharp REAL, brightness REAL, clipped REAL,
 quality REAL, usable INTEGER DEFAULT 1, slowmo INTEGER DEFAULT 0, crop_vertical INTEGER, crop_horizontal INTEGER,
 confidence REAL, detail TEXT DEFAULT '{}', like_id INTEGER, thumb BLOB);
CREATE INDEX IF NOT EXISTS s_asset ON segments(asset_id);
CREATE TABLE IF NOT EXISTS transcripts(id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE, start REAL, end REAL, text TEXT, lang TEXT, english TEXT);
CREATE INDEX IF NOT EXISTS t_asset ON transcripts(asset_id);
-- Small frames waiting for a description. Emptied as soon as each one is described, so a pause loses nothing.
CREATE TABLE IF NOT EXISTS shots(segment_id INTEGER, t REAL, jpeg BLOB, PRIMARY KEY(segment_id, t));
-- Suggested in and out points. Only suggestions: nothing is ever cut or removed.
CREATE TABLE IF NOT EXISTS moments(id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE, segment_id INTEGER, start REAL, end REAL, kind TEXT, what TEXT, why TEXT, quality REAL, cinematic REAL, confidence REAL, margin REAL, tier INTEGER DEFAULT 2);
CREATE INDEX IF NOT EXISTS m_asset ON moments(asset_id);
CREATE INDEX IF NOT EXISTS m_kind ON moments(kind);
CREATE TABLE IF NOT EXISTS sounds(asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE, name TEXT, start REAL, end REAL, conf REAL, over REAL, clean REAL);
CREATE INDEX IF NOT EXISTS n_name ON sounds(name);
CREATE INDEX IF NOT EXISTS n_asset ON sounds(asset_id);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, start REAL, end REAL, day TEXT, place TEXT, country TEXT, lat REAL, lon REAL, km REAL, items INTEGER, videos INTEGER, seconds REAL, about TEXT);
CREATE TABLE IF NOT EXISTS vectors(segment_id INTEGER, kind TEXT, vec BLOB, PRIMARY KEY(segment_id, kind)) WITHOUT ROWID;
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(seen, speech, place, feel, tokenize='porter unicode61 remove_diacritics 2');
-- Songs, exact visual moments and generated sequences (1.2). Every version of a sequence is kept.
CREATE TABLE IF NOT EXISTS music(id TEXT PRIMARY KEY, path TEXT, name TEXT, version INTEGER, made REAL, data TEXT);
CREATE TABLE IF NOT EXISTS traces(segment_id INTEGER PRIMARY KEY, version INTEGER, data BLOB);
CREATE TABLE IF NOT EXISTS anchors(id INTEGER PRIMARY KEY, segment_id INTEGER, t REAL, kind TEXT, confidence REAL, plus_minus REAL, before REAL, after REAL, why TEXT);
CREATE INDEX IF NOT EXISTS k_segment ON anchors(segment_id);
CREATE TABLE IF NOT EXISTS sequences(id INTEGER PRIMARY KEY, project TEXT, version INTEGER, made REAL, note TEXT, data TEXT, UNIQUE(project, version));
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, started REAL, ended REAL, state TEXT, stats TEXT);
"""


# Columns added since layout 1.
NEW = dict(
    assets=dict(sound_v="INTEGER DEFAULT 0", deep_v="INTEGER DEFAULT 0", event_id="INTEGER"),
    segments=dict(
        action="TEXT DEFAULT ''", roles="TEXT DEFAULT '[]'", appeal="REAL", cinematic="REAL", emotion="REAL", cap_v="INTEGER DEFAULT 0"
    ),
    transcripts=dict(conf="REAL", vad="REAL", status="TEXT", why="TEXT DEFAULT ''"),
)
READ_ONLY = False


def reader():
    """Search only ever reads. This never creates, upgrades or locks anything, so it also works where writing is not allowed."""
    global READ_ONLY
    READ_ONLY = True


def connect_reader():
    if not DB.exists():
        raise RuntimeError("There is no catalog yet. Open Fieldnotes and press Read & Update Data.")
    path = "file:" + urllib.parse.quote(str(DB))
    c = None
    try:
        c = sqlite3.connect(path + "?mode=ro", uri=True, timeout=10)
        c.execute("SELECT 1 FROM sqlite_master").fetchone()
    except sqlite3.OperationalError:
        # With the app closed, SQLite wants to create a small helper file first. If that is not allowed, read the file as it stands.
        c = sqlite3.connect(path + "?mode=ro&immutable=1", uri=True)
        c.execute("SELECT 1 FROM sqlite_master").fetchone()
        _local.frozen = True
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA query_only=ON")
    c.execute("PRAGMA cache_size=-32000")
    if c.execute("PRAGMA user_version").fetchone()[0] < LAYOUT:
        c.close()
        raise RuntimeError("The catalog is from an older version. Open the Fieldnotes app once to upgrade it.")
    return c


def refresh():
    """A file opened as it stands does not notice changes, so it is opened again for the next request."""
    if getattr(_local, "frozen", False):
        _local.c.close()
        del _local.c, _local.frozen


def connect():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA foreign_keys=ON")
    return c


_local = threading.local()


def tool(name, bundled=None):
    """A helper program: the copy inside the app if there is one, else Homebrew's, else whatever is on PATH."""
    places = ([bundled] if bundled else []) + [Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name]
    return next((p for p in places if p.exists()), Path(shutil.which(name) or name))


def db():
    """One connection per thread."""
    if not hasattr(_local, "c"):
        _local.c = connect_reader() if READ_ONLY else connect()
    return _local.c


def setup():
    """Create or upgrade the catalog. Only the app does this, never a search."""
    for d in (DATA, TMP, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    c = db()
    old = c.execute("PRAGMA user_version").fetchone()[0]
    had = c.execute("SELECT count(*) FROM sqlite_master WHERE name='assets'").fetchone()[0]
    if had and old < LAYOUT:
        c.commit()
        backup(DATA / "Backups" / time.strftime("before-upgrade-%Y%m%d-%H%M%S.sqlite"))  # checked copy first
    c.executescript(SCHEMA)
    for table, cols in NEW.items():
        have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
        for k, t in cols.items():
            if k not in have:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {k} {t}")
    if had and old < 2:  # older transcripts were never checked, so they wait outside normal results until they are
        c.execute("UPDATE transcripts SET status='check', why='from an older version, not checked yet' WHERE status IS NULL")
        c.execute("DROP TABLE IF EXISTS frames")
        for r in c.execute("SELECT DISTINCT asset_id FROM transcripts").fetchall():
            index_words(c, r[0])
    c.execute("CREATE INDEX IF NOT EXISTS a_event ON assets(event_id)")
    c.execute(f"PRAGMA user_version={LAYOUT}")
    c.execute("INSERT OR IGNORE INTO sources(kind,name,path) VALUES('photos','Apple Photos','photos')")
    c.commit()
    if not TOKEN.exists():
        TOKEN.write_text(secrets.token_urlsafe(32))


def settings():
    s = dict(DEFAULTS)
    s.update({r["key"]: json.loads(r["value"]) for r in db().execute("SELECT * FROM settings")})
    return s


def set_setting(key, value):
    if key not in DEFAULTS or type(value) is not type(DEFAULTS[key]):
        raise ValueError(f"Unknown setting or wrong type: {key}")
    if key in ("date_from", "date_to"):
        time.strptime(value, "%Y-%m-%d")
    db().execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, json.dumps(value)))
    db().commit()


def free_gb():
    v = os.statvfs(DATA)
    return v.f_bavail * v.f_frsize / 1e9


def size_of(folder):
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file())


def clear_tmp():
    """Only ever touches Fieldnotes' own scratch folder."""
    for f in sorted(TMP.rglob("*"), reverse=True):
        f.rmdir() if f.is_dir() and not f.is_symlink() else f.unlink(missing_ok=True)


def drop_segments(c, asset_id):
    """Returns the old ids in order, so a clip that is read again keeps them."""
    ids = [r[0] for r in c.execute("SELECT id FROM segments WHERE asset_id=? ORDER BY idx", (asset_id,))]
    for i in ids:
        c.execute("DELETE FROM words WHERE rowid=?", (i,))
        c.execute("DELETE FROM vectors WHERE segment_id=?", (i,))
        c.execute("DELETE FROM shots WHERE segment_id=?", (i,))
        c.execute("DELETE FROM traces WHERE segment_id=?", (i,))
        c.execute("DELETE FROM anchors WHERE segment_id=?", (i,))
    c.execute("DELETE FROM moments WHERE asset_id=?", (asset_id,))
    c.execute("DELETE FROM segments WHERE asset_id=?", (asset_id,))
    return ids


def plain(x):
    return (x or "").replace("_", " ")


def index_words(c, asset_id):
    """Rebuild the full-text rows of one asset. Doubtful speech stays out."""
    a = c.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
    lines = c.execute("SELECT * FROM transcripts WHERE asset_id=? AND status='ok'", (asset_id,)).fetchall()
    noise = c.execute("SELECT name,start,end FROM sounds WHERE asset_id=? AND conf>=0.5", (asset_id,)).fetchall()
    best = c.execute("SELECT segment_id,kind,what FROM moments WHERE asset_id=? AND kind!='steady_shot'", (asset_id,)).fetchall()
    for s in c.execute("SELECT * FROM segments WHERE asset_id=?", (asset_id,)).fetchall():
        inside = lambda t: a["kind"] == "photo" or (t["end"] > s["start"] and t["start"] < s["end"])
        said = [t for t in lines if inside(t)]
        js = lambda k: " ".join(plain(x) for x in json.loads(s[k] or "[]"))
        seen = " ".join(
            filter(
                None,
                [
                    s["description"],
                    s["action"],
                    js("tags"),
                    js("labels"),
                    s["activity"],
                    s["landmark"],
                    plain(s["environment"]),
                    s["setting"],
                    plain(s["daytime"]),
                    s["weather"],
                    plain(s["light"]),
                    s["shot"],
                    s["motion"],
                    s["expression"],
                    s["text_seen"],
                    " ".join(x[0] for x in json.loads(s["colors"])),
                    " ".join({plain(n["name"]) for n in noise if inside(n)}),
                    " ".join(plain(m["kind"]) + " " + m["what"] for m in best if m["segment_id"] == s["id"]),
                    a["camera"],
                ],
            )
        )
        c.execute("DELETE FROM words WHERE rowid=?", (s["id"],))
        c.execute(
            "INSERT INTO words(rowid,seen,speech,place,feel) VALUES(?,?,?,?,?)",
            (
                s["id"],
                seen,
                " ".join(t["text"] + " " + (t["english"] or "") for t in said),
                " ".join(filter(None, [a["place"], a["country"]])),
                js("moods") + " " + js("roles"),
            ),
        )


def backup(dest=None):
    dest = Path(dest or DATA / "Backups" / time.strftime("catalog-%Y%m%d-%H%M%S.sqlite"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = sqlite3.connect(dest)
    with out:
        db().backup(out)
    ok = out.execute("PRAGMA integrity_check").fetchone()[0]
    out.close()
    if ok != "ok":
        raise RuntimeError("The backup failed its check")
    return str(dest)


def export(dest=None):
    """Everything except previews and vectors, one JSON object per line."""
    dest = Path(dest or DATA / "Backups" / time.strftime("catalog-%Y%m%d-%H%M%S.jsonl"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    c = db()
    with open(dest, "w") as f:
        for a in c.execute("SELECT * FROM assets WHERE missing=0 ORDER BY created"):
            r = dict(a)
            r["segments"] = [
                {k: s[k] for k in s.keys() if k != "thumb"}
                for s in c.execute("SELECT * FROM segments WHERE asset_id=? ORDER BY idx", (a["id"],))
            ]
            r["transcript"] = [
                dict(t)
                for t in c.execute(
                    "SELECT start,end,text,lang,english,status,why,conf FROM transcripts WHERE asset_id=? ORDER BY start", (a["id"],)
                )
            ]
            r["moments"] = [dict(m) for m in c.execute("SELECT * FROM moments WHERE asset_id=? ORDER BY start", (a["id"],))]
            r["sounds"] = [
                dict(n) for n in c.execute("SELECT name,start,end,conf,over,clean FROM sounds WHERE asset_id=? ORDER BY start", (a["id"],))
            ]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(dest)
