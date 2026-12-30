"""The local service behind the app window. Answers only this Mac, and only with the private key."""

import hmac
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit
import anchors
import core
import music
import pipeline
import resolve
import search
import sequence

P = pipeline.Pipeline()
KEY = ""
JOBS = {}
JOB_LOCK = threading.Lock()


def truthy(x):
    return x in (True, 1, "1", "true", "True")


def retrieve(name, clips, photos=False):
    """Fetching originals can take minutes, so it runs as a job."""
    if not isinstance(clips, list) or not 0 < len(clips) <= 100:
        raise ValueError("Pick between 1 and 100 clips")
    resolve.folder(name)
    n = str(len(JOBS) + 1)
    JOBS[n] = j = dict(job=n, project=name, state="working", message="Starting")

    def go():
        with JOB_LOCK:
            w = pipeline.Worker()
            try:
                j.update(resolve.gather(name, clips, w, lambda m: j.update(message=m), photos), state="done", message="Ready")
            except Exception as e:
                j.update(state="failed", message=str(e)[:300])
            finally:
                w.close()

    threading.Thread(target=go, daemon=True).start()
    return dict(j)


def job(work, **info):
    """Runs work(worker, say) in the background, one at a time."""
    n = str(len(JOBS) + 1)
    JOBS[n] = j = dict(job=n, state="working", message="Starting", **info)

    def go():
        with JOB_LOCK:
            w = pipeline.Worker()
            try:
                j.update(work(w, lambda m: j.update(message=m)))
                j.update(state="done", message="Ready")
            except Exception as e:
                j.update(state="failed", message=str(e).strip("'\"")[:300])
            finally:
                w.close()

    threading.Thread(target=go, daemon=True).start()
    return dict(j)


def generate(b):
    if not str(b.get("project") or "").strip():
        raise ValueError("Give the project a name")
    if not b.get("music"):
        raise ValueError("Give the path of a music file on this Mac")
    home = resolve.folder(b["project"])
    f = home / resolve.MANIFEST
    if f.exists() and not json.loads(f.read_text()).get("sequence"):
        raise ValueError(f"There is already a project named {home.name}. It stays as it is. Pick another name.")
    bad = set(b) - {
        "project",
        "music",
        "music_start",
        "duration",
        "exact",
        "aspect",
        "style",
        "query",
        "brief",
        "wishes",
        "place",
        "date_from",
        "date_to",
        "event",
        "exclude_places",
        "exclude_ids",
        "clip_sound",
        "cut_times",
    }
    if bad:
        raise ValueError(f"Unknown option: {', '.join(sorted(bad))}")
    return job(lambda w, say: dict(sequence=sequence.brief(sequence.make(dict(b, project=home.name), w, say))), project=home.name)


def revise(b):
    p = b.pop("project")
    sequence.load(p, b.get("version"))
    return job(lambda w, say: dict(sequence=sequence.brief(sequence.revise(p, w, say, **b))), project=p)


def analyze(ids):
    """A closer look at a few chosen clips. Limited, so no assistant can start a full read of the library."""
    ids = [int(i) for i in ids] if isinstance(ids, list) else []
    if not 0 < len(ids) <= 10:
        raise ValueError("Pick between 1 and 10 clips")
    assets = {r[0] for r in core.db().execute(f"SELECT asset_id FROM segments WHERE id IN ({','.join(map(str, ids))})")}
    if not assets:
        raise KeyError("No such clips")
    if P.state == "running":
        raise ValueError("Fieldnotes is busy reading. Try again when it is done or paused.")
    n = str(len(JOBS) + 1)
    JOBS[n] = j = dict(job=n, state="working", message="Starting")
    if not P.start(discover=False, ids=sorted(assets), deep=True):
        raise ValueError("Fieldnotes is busy. Try again in a moment.")

    def follow():
        while P.thread.is_alive():
            j.update(message=f"{P.stage} {P.message}".strip())
            time.sleep(0.5)
        failed = [
            r[0] for r in core.db().execute(f"SELECT error FROM assets WHERE id IN ({','.join(map(str, assets))}) AND error IS NOT NULL")
        ]
        found = [
            r[0]
            for r in core.db().execute(f"SELECT min(id) FROM segments WHERE asset_id IN ({','.join(map(str, assets))}) GROUP BY asset_id")
        ]
        j.update(
            message=P.message,
            clips=search.details(
                [i for i in ids if core.db().execute("SELECT 1 FROM segments WHERE id=?", (i,)).fetchone()] or found, ["scenes", "moments"]
            )["results"],
            **({"problems": failed} if failed else {}),
        )
        j["state"] = "failed" if P.state == "error" else "done"

    threading.Thread(target=follow, daemon=True).start()
    return dict(j)


def add_source(path):
    p = Path(path).expanduser().resolve()
    if not p.is_dir():
        raise ValueError("That folder does not exist")
    if p.suffix == ".photoslibrary" or p in (Path("/"), core.HOME):
        raise ValueError("Pick a folder that holds media")
    for r in core.db().execute("SELECT path FROM sources WHERE kind='folder'"):
        q = Path(r["path"])
        if p == q or q in p.parents or p in q.parents:
            raise ValueError("That folder overlaps one that is already added")
    core.db().execute("INSERT INTO sources(kind,name,path) VALUES('folder',?,?)", (p.name, str(p)))
    core.db().commit()
    return dict(added=str(p))


def remove_source(id):
    """Forgets a folder. The media itself is never touched."""
    c = core.db()
    if P.state == "running":
        raise ValueError("Pause the update first")
    if c.execute("SELECT kind FROM sources WHERE id=?", (id,)).fetchone()["kind"] == "photos":
        raise ValueError("Apple Photos can't be removed")
    for r in c.execute("SELECT id FROM assets WHERE source_id=?", (id,)).fetchall():
        core.drop_segments(c, r["id"])
        c.execute("DELETE FROM assets WHERE id=?", (r["id"],))
    c.execute("DELETE FROM sources WHERE id=?", (id,))
    c.commit()
    return dict(removed=id)


def get(path, q):
    part = path.strip("/").split("/")
    if path == "/status":
        return P.status()
    if path == "/search":
        text = q.pop("q", "")
        return search.search(
            text,
            **{
                k: (
                    [x.strip() for x in v.split(",")]
                    if k in ("exclude", "mood", "daytime", "environment", "shot", "weather", "light", "role", "fields")
                    else v
                )
                for k, v in q.items()
            },
        )
    if path == "/speech":
        return search.speech(q.pop("q"), **q)
    if path == "/overview":
        return search.overview()
    if path == "/moments":
        return search.search_moments(q.pop("q", ""), **q)
    if path == "/sound":
        return search.search_sound(q.pop("q"), **q)
    if path == "/event":
        return search.get_event(**q)
    if path == "/sequences":
        return dict(sequences=sequence.names(), styles=list(sequence.STYLES), shapes=list(sequence.ASPECTS))
    if path == "/sequence":
        d = sequence.load(q["project"], int(q["version"]) if q.get("version") else None)
        return d | dict(music=sequence.song(d)) if truthy(q.get("full")) else sequence.brief(d, truthy(q.get("detail")))
    if path == "/projects":
        return dict(projects=resolve.projects())
    if part[0] == "clip":
        return search.details([int(part[1])], q["include"].split(",") if q.get("include") else search.SECTIONS)["results"][0]
    if part[0] == "similar":
        return search.similar(int(part[1]), q.get("limit", 12), q.get("mode", "alike"))
    if part[0] == "job":
        return JOBS[part[1]]
    raise KeyError("No such address")


def post(path, b):
    if path == "/run":
        return dict(started=P.start(discover=b.get("discover", True), limit=b.get("limit"), ids=b.get("ids")))
    if path == "/pause":
        P.stop("paused")
        return P.status()
    if path == "/resume":
        return dict(started=P.resume())
    if path == "/cancel":
        P.stop("idle")
        return P.status()
    if path == "/retry":
        return dict(retrying=P.retry())
    if path == "/settings":
        for k, v in b.items():
            core.set_setting(k, v)
        return core.settings()
    if path == "/sources":
        return add_source(b["path"])
    if path == "/sources/remove":
        return remove_source(int(b["id"]))
    if path == "/analyze":
        return analyze(b.get("ids"))
    if path == "/story":
        return search.story(b.pop("beats"), **b)
    if path == "/retrieve":
        return retrieve(b["project"], b["clips"], truthy(b.get("photos")))
    if path == "/music":
        m = music.get(b["path"])
        return music.brief(m, float(b.get("start") or 0), b.get("end"), truthy(b.get("detail")))
    if path == "/anchors":
        ids = [int(i) for i in b.pop("ids", None) or []]
        if truthy(b.pop("find_new", False)):
            if not 0 < len(ids) <= 12:
                raise ValueError("Pick between 1 and 12 clips")
            return job(lambda w, say: dict(read=anchors.refine(ids, w, say), **anchors.search(ids, **b)))
        return anchors.search(ids, **b)
    if path == "/sequence":
        return generate(b)
    if path == "/sequence/revise":
        return revise(b)
    if path == "/sequence/options":
        return sequence.replacements(b.pop("project"), b.pop("shot"), **b)
    if path == "/sequence/export":
        return job(lambda w, say: resolve.export_sequence(b["project"], w, say, b.get("version")), project=b["project"])
    if path == "/cleanup":
        return resolve.cleanup(b["project"], b.get("confirm") is True)
    if path == "/backup":
        return dict(file=core.backup())
    if path == "/export":
        return dict(file=core.export())
    raise KeyError("No such address")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, body, kind="application/json"):
        d = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(d)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(d)

    def handle_any(self, method):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 1 << 20))
            # The Host check stops web pages from reaching in through a trick domain name.
            if (self.headers.get("Host") or "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.reply(403, dict(error="Local use only"))
            if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), ("Bearer " + KEY).encode()):
                return self.reply(401, dict(error="Missing or wrong key"))
            u = urlsplit(self.path)
            if method == "GET" and u.path.startswith("/thumb/"):
                r = core.db().execute("SELECT thumb FROM segments WHERE id=?", (int(u.path[7:]),)).fetchone()
                return self.reply(200, r["thumb"], "image/jpeg") if r and r["thumb"] else self.reply(404, dict(error="No preview"))
            self.reply(200, get(u.path, dict(parse_qsl(u.query))) if method == "GET" else post(u.path, json.loads(body or b"{}")))
        except (KeyError, IndexError) as e:
            self.reply(404, dict(error=str(e).strip("'\"") or "Not found"))
        except (ValueError, TypeError) as e:
            self.reply(400, dict(error=str(e)))
        except BrokenPipeError:
            pass
        except Exception as e:
            self.reply(500, dict(error=str(e)[:300]))

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")


def main():
    global KEY
    core.setup()
    KEY = core.TOKEN.read_text().strip()
    port = int(os.environ.get("FIELDNOTES_PORT") or core.settings()["port"])
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    core.db().execute("UPDATE runs SET state='interrupted' WHERE state='running'")
    core.db().commit()
    core.clear_tmp()
    parent = os.getppid()

    def quit(*a):
        P.flag.set()
        search.embed_query.close()
        threading.Thread(target=srv.shutdown).start()

    def watch():  # leave when the app window is gone, even after a crash
        while os.getppid() == parent:
            time.sleep(2)
        quit()

    signal.signal(signal.SIGTERM, quit)
    if "--app" in sys.argv:
        threading.Thread(target=watch, daemon=True).start()
    print("ready", flush=True)
    srv.serve_forever()
    if P.thread:
        P.thread.join(25)


if __name__ == "__main__":
    main()
