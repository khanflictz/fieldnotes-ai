"""Read & Update Data: discover, analyze only what is new, save, clean up. Safe to stop at any point."""

import base64
import collections
import contextlib
import hashlib
import itertools
import json
import os
import queue
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ai
import core
import events
import guard
import moments
import places

V = core.VERSIONS
VIDEO = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".3gp", ".insv", ".lrv"}
PHOTO = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".dng", ".arw", ".cr2", ".cr3", ".nef", ".raf", ".rw2", ".tif", ".tiff", ".webp"}
SKIP = {".lrv"}  # DJI and GoPro low-resolution twins


class Stop(Exception):
    pass


class Hold(Exception):
    """The Mac needs a break. The batch is dropped, finished steps stay saved, and the run goes on by itself later."""


class Worker:
    """The Swift half of the app, driven over a pipe. Answers can arrive in any order."""

    def __init__(self):
        self.p = subprocess.Popen(
            [str(core.WORKER), "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        self.wait, self.ids, self.lock = {}, itertools.count(1), threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            r = json.loads(line)
            q = self.wait.pop(r["n"], None)
            if q:
                q.put(r)
        with self.lock:
            self.dead = True
            for q in self.wait.values():
                q.put(dict(ok=False, error="The media reader stopped"))

    dead = False

    def ask(self, timeout=300, **req):
        q = queue.Queue()
        n = next(self.ids)
        with self.lock:
            if self.dead:
                raise RuntimeError("The media reader stopped")
            self.wait[n] = q
            self.p.stdin.write(json.dumps(dict(req, n=n)) + "\n")
            self.p.stdin.flush()
        try:
            r = q.get(timeout=timeout)
        except queue.Empty:
            self.wait.pop(n, None)
            raise TimeoutError("Took too long, will try again later")
        if not r.pop("ok"):
            raise RuntimeError(r.get("error", "Unknown problem"))
        return r

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(3)
        except Exception:
            self.p.kill()
            self.p.wait()


def scope_sql(s, a="a"):
    """Which assets the current settings ask for. `a` is the table alias."""
    q = f"{a}.missing=0 AND {a}.screenshot=0"
    if not s["include_photos"]:
        q += f" AND {a}.kind='video'"
    q += f" AND NOT ({a}.kind='video' AND {a}.duration>0 AND {a}.duration<1)"  # under a second is no use in a video
    if s["only_country"]:
        q += " AND {}.country='{}'".format(a, s["only_country"].replace("'", "''"))
    if s["limit_dates"]:
        lo = time.mktime(time.strptime(s["date_from"], "%Y-%m-%d"))
        hi = time.mktime(time.strptime(s["date_to"], "%Y-%m-%d")) + 86400
        q += f" AND {a}.created>={lo} AND {a}.created<{hi}"
    return q


DONE = " AND ".join(f"a.{k}_v>={v}" for k, v in V.items())
MAX_TRIES = 3
TALK = ("speech", "shout", "whispering", "singing", "children_shouting", "babble", "chatter", "conversation", "narration_monologue")


class Pipeline:
    def __init__(self):
        self.state, self.stage, self.message, self.thread = "idle", "", "", None
        self.flag = threading.Event()
        self.want = None
        self.stats = {}
        self.recent = collections.deque(maxlen=400)
        self.guard = None
        self.rest = {}

    # ---- controls ----
    def start(self, discover=True, limit=None, ids=None, deep=False):
        if self.thread and self.thread.is_alive():
            return False
        self.flag.clear()
        self.want = None
        self.state = "running"
        self.message = "Starting"
        self.recent.clear()
        self.thread = threading.Thread(target=self._run, args=(discover, limit, ids, deep), daemon=True)
        self.thread.start()
        return True

    def resume(self):
        """Goes on with exactly what was paused, never with more."""
        return self.start(discover=False, **(self.rest if self.state == "paused" else {}))

    def halted(self):
        return self.flag.is_set() or bool(self.guard and self.guard.hold)

    def stop(self, want):
        if self.state == "running":
            self.want = want
            self.message = "Finishing the current step"
            self.flag.set()
        elif self.state == "paused" and want == "idle":
            self.state = "idle"
            self.message = "Canceled. Finished work is saved."

    def retry(self):
        c = core.db()
        n = c.execute("UPDATE assets SET attempts=0, error=NULL WHERE error IS NOT NULL").rowcount
        c.commit()
        self.start(discover=False)
        return n

    def check(self):
        if self.flag.is_set():
            raise Stop
        if self.guard and self.guard.hold:
            raise Hold

    def say(self, stage, msg=""):
        self.stage, self.message = stage, msg

    # ---- the run ----
    def _run(self, discover, limit, ids, deep=False):
        c = core.db()
        s = core.settings()
        t0 = time.time()
        awake = None
        self.stats = dict(videos=0, photos=0, failed=0, reused=0, seconds=0, stages=collections.Counter())
        run = c.execute("INSERT INTO runs(started,state) VALUES(?,'running')", (t0,)).lastrowid
        c.commit()
        end = "done"
        worker = None
        restarts = 0
        self.rest = dict(limit=limit, ids=ids, deep=deep)

        def wake():
            return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])

        try:
            awake = wake()
            core.clear_tmp()
            worker = Worker()
            if discover:
                self.discover(worker, s)
            left = limit
            self.guard = None if deep else guard.Guard(s["min_free_gb"])  # a closer look is short and somebody is waiting for it
            while True:
                try:
                    self.check()
                    rows = self.pick(c, s, min(s["batch"], left) if left else s["batch"], ids)
                    if not rows:
                        break
                    if worker.dead:
                        if restarts >= 5:
                            raise RuntimeError("The media reader keeps stopping. Press Read & Update Data to continue.")
                        restarts += 1
                        worker.close()
                        worker = Worker()
                    self.batch(c, s, worker, rows)
                    if left is not None:
                        left -= len(rows)
                        self.rest["limit"] = left
                        if left <= 0:
                            break
                except (Hold, InterruptedError):
                    if self.flag.is_set():
                        raise Stop
                    c.rollback()
                    core.clear_tmp()
                    awake.terminate()
                    awake.wait()  # the Mac may sleep while it waits
                    if not self.guard.rest(self.flag, lambda m: self.say("", m)):
                        raise Stop
                    awake = wake()
            if deep:
                self.closer(c, s, worker, ids)
            self.say("Grouping into events")
            events.rebuild(c)
            self.message = "Up to date" if not limit else "Sample finished"
        except (Stop, InterruptedError):
            c.rollback()
            end = self.want or "idle"
            self.message = "Paused. Progress is saved." if end == "paused" else "Canceled. Finished work is saved."
        except Exception as e:
            c.rollback()
            end = "error"
            self.message = str(e)[:300]
        finally:
            if worker:
                worker.close()
            if awake:
                awake.terminate()
            core.clear_tmp()
            if self.guard:
                self.stats["mac"] = self.guard.report()
                self.guard.close()
                self.guard = None
            self.stats["seconds"] = round(time.time() - t0, 1)
            c.execute("UPDATE runs SET ended=?,state=?,stats=? WHERE id=?", (time.time(), end, json.dumps(self.stats), run))
            c.commit()
            self.stage = ""
            self.state = "idle" if end == "done" else end

    def pick(self, c, s, n, ids=None):
        extra = f" AND a.id IN ({','.join(str(int(i)) for i in ids)})" if ids else ""
        base = "a.missing=0" if ids else scope_sql(s)
        return c.execute(
            f"""SELECT a.*, s.kind sk, s.path spath FROM assets a JOIN sources s ON s.id=a.source_id
            WHERE {base}{extra} AND s.online=1 AND NOT({DONE}) AND a.attempts<{MAX_TRIES}
            ORDER BY a.attempts, a.kind='photo', a.favorite DESC, a.created DESC LIMIT ?""",
            (n,),
        ).fetchall()

    # ---- discovery ----
    def discover(self, worker, s):
        c = core.db()
        for src in c.execute("SELECT * FROM sources").fetchall():
            self.check()
            if src["kind"] == "photos":
                self.say("Reading Photos", "Dates, places and sizes only")
                try:
                    self.photos(c, worker, src)
                except RuntimeError as e:
                    if "access" not in str(e).lower() or c.execute("SELECT count(*) FROM sources WHERE kind!='photos'").fetchone()[0] == 0:
                        raise
                    self.message = str(e)
            else:
                online = Path(src["path"]).is_dir()
                c.execute("UPDATE sources SET online=? WHERE id=?", (online, src["id"]))
                c.commit()
                if online:
                    self.say("Reading " + src["name"])
                    self.folder(c, src)
        self.locate(c)
        events.rebuild(c)

    def photos(self, c, worker, src):
        out = core.TMP / "inventory.jsonl"
        worker.ask(cmd="inventory", out=str(out), timeout=600)
        known = {r["uid"]: r for r in c.execute("SELECT id,uid,change_key,meta FROM assets WHERE source_id=?", (src["id"],))}
        seen, now = set(), time.time()
        for line in open(out):
            r = json.loads(line)
            uid = "photos:" + r["id"]
            seen.add(uid)
            # Photos bumps the modified date for favorites and albums too, so only real picture changes count.
            key = f"{r['w']}x{r['h']}:{round(r['duration'], 2)}:{int(r.get('adj', 0))}"
            row = known.get(uid)
            kind = "video" if r["video"] else "photo"
            vals = dict(
                created=r["time"],
                day=places.local_day(r["time"], r.get("lon")),
                lat=r.get("lat"),
                lon=r.get("lon"),
                alt=r.get("alt"),
                favorite=r["fav"],
                screenshot=r["screen"],
                missing=0,
            )
            if row is None or row["change_key"] != key:
                vals.update(
                    ref=r["id"],
                    kind=kind,
                    change_key=key,
                    duration=r["duration"],
                    width=r["w"],
                    height=r["h"],
                    source_id=src["id"],
                    uid=uid,
                    meta=json.dumps(dict(mod=r["mod"], hfr=r["hfr"])),
                    native_v=0,
                    sound_v=0,
                    speech_v=0,
                    caption_v=0,
                    embed_v=0,
                    deep_v=0,
                    attempts=0,
                    error=None,
                    updated=now,
                )
            self.upsert(c, row["id"] if row else None, vals)
        for uid, row in known.items():
            if uid not in seen:
                c.execute("UPDATE assets SET missing=1 WHERE id=?", (row["id"],))
        c.execute("UPDATE sources SET online=1,last_scan=? WHERE id=?", (now, src["id"]))
        c.commit()
        out.unlink()

    @staticmethod
    def upsert(c, id, vals):
        if id:
            c.execute(f"UPDATE assets SET {','.join(k + '=?' for k in vals)} WHERE id=?", (*vals.values(), id))
            return id
        return c.execute(f"INSERT INTO assets({','.join(vals)}) VALUES({','.join('?' * len(vals))})", tuple(vals.values())).lastrowid

    @staticmethod
    def fingerprint(f, size):
        h = hashlib.sha1(str(size).encode(), usedforsecurity=False)
        with open(f, "rb") as fh:
            h.update(fh.read(65536))
            fh.seek(max(0, size - 65536))
            h.update(fh.read(65536))
        return h.hexdigest()

    def folder(self, c, src):
        root = Path(src["path"])
        known = {r["ref"]: r for r in c.execute("SELECT * FROM assets WHERE source_id=?", (src["id"],))}
        seen, fresh = set(), []
        for base, dirs, files in os.walk(root):
            self.check()
            dirs[:] = [d for d in dirs if not d.startswith(".") and not d.endswith((".photoslibrary", ".app", ".fcpbundle"))]
            for name in files:
                ext = Path(name).suffix.lower()
                if name.startswith(".") or ext in SKIP or ext not in VIDEO | PHOTO:
                    continue
                f = Path(base) / name
                st = f.stat()
                ref = str(f.relative_to(root))
                seen.add(ref)
                key = f"{st.st_size}:{int(st.st_mtime)}"
                if ref in known and known[ref]["change_key"] == key:
                    if known[ref]["missing"]:
                        c.execute("UPDATE assets SET missing=0 WHERE id=?", (known[ref]["id"],))
                    continue
                fresh.append((f, ref, key, st.st_size, ext))
        gone = {r["fingerprint"]: r for ref, r in known.items() if ref not in seen}
        for i in range(0, len(fresh), 100):
            self.check()
            part = fresh[i : i + 100]
            self.say("Reading " + src["name"], f"{i + len(part)} of {len(fresh)} new files")
            meta = exif([str(p[0]) for p in part])
            for f, ref, key, size, ext in part:
                fp = self.fingerprint(f, size)
                old = known.get(ref) or gone.get(fp)
                if old is not None and old["fingerprint"] == fp:  # renamed, moved or only touched
                    c.execute("UPDATE assets SET ref=?,filename=?,change_key=?,missing=0 WHERE id=?", (ref, f.name, key, old["id"]))
                    continue
                twin = c.execute("SELECT id FROM assets WHERE fingerprint=? AND missing=0", (fp,)).fetchone()
                if twin:  # the same file twice is cataloged once
                    continue
                m = meta.get(str(f), {})
                vals = technical(m, f)
                vals.update(
                    uid=f"file:{src['id']}:{fp}",
                    source_id=src["id"],
                    ref=ref,
                    filename=f.name,
                    kind="video" if ext in VIDEO else "photo",
                    change_key=key,
                    fingerprint=fp,
                    missing=0,
                    native_v=0,
                    sound_v=0,
                    speech_v=0,
                    caption_v=0,
                    embed_v=0,
                    deep_v=0,
                    attempts=0,
                    error=None,
                    updated=time.time(),
                )
                vals["created"] = vals.get("created") or f.stat().st_mtime
                vals["day"] = places.local_day(vals["created"], vals.get("lon"))
                self.upsert(c, known[ref]["id"] if ref in known else None, vals)
            c.commit()
        for ref, r in known.items():
            if ref not in seen and not c.execute("SELECT 1 FROM assets WHERE id=? AND ref!=?", (r["id"], ref)).fetchone():
                c.execute("UPDATE assets SET missing=1 WHERE id=?", (r["id"],))
        c.execute("UPDATE sources SET last_scan=? WHERE id=?", (time.time(), src["id"]))
        c.commit()

    def locate(self, c):
        """Country, city and sun height for anything that has GPS and no place yet."""
        cities = places.load_cities()
        for r in c.execute("SELECT id,lat,lon,created FROM assets WHERE lat IS NOT NULL AND country IS NULL").fetchall():
            c.execute(
                "UPDATE assets SET country=?,place=?,sun=? WHERE id=?",
                (
                    places.country(r["lat"], r["lon"]) or "Unknown",
                    places.city(r["lat"], r["lon"], cities),
                    round(places.sun(r["created"], r["lat"], r["lon"]), 1),
                    r["id"],
                ),
            )
        c.commit()

    # ---- one batch ----
    def batch(self, c, s, worker, rows):
        t0 = time.time()
        ok, wavs = [], {}
        n = f"{len(rows)} items"
        # 1. Apple Vision, movement and sound
        self.say("Looking and listening", n)
        t = time.time()

        def source(r):
            return dict(id=r["ref"]) if r["sk"] == "photos" else dict(path=str(Path(r["spath"]) / r["ref"]))

        def need(r):
            """Only the steps that are missing or out of date. Newer speech rules never cause pictures to be read again."""
            if r["native_v"] < V["native"]:
                return "all", []
            stills = (
                [
                    x
                    for x in c.execute(
                        "SELECT id,detail FROM segments s WHERE asset_id=? AND basic=0 AND cap_v<? AND NOT EXISTS(SELECT 1 FROM shots WHERE segment_id=s.id)",
                        (r["id"], V["caption"]),
                    )
                ]
                if r["caption_v"] < V["caption"]
                else []
            )
            sound = r["sound_v"] < V["sound"] or r["speech_v"] < V["speech"]
            return ("sound" if sound and r["kind"] == "video" else "silent" if sound else None), [
                (x["id"], json.loads(x["detail"] or "{}").get("times") or [0]) for x in stills
            ]

        plan = {r["id"]: need(r) for r in rows}

        def native(r):
            if self.halted():
                return None
            what, stills = plan[r["id"]]
            a = {}
            common = dict(source(r), video=r["kind"] == "video", network=s["use_icloud"])
            try:
                if what in ("all", "sound"):
                    q = dict(common, cmd="analyze", sound_only=what == "sound")
                    if r["kind"] == "video" and core.size_of(core.TMP) < s["temp_limit_gb"] * 1e9:
                        q["wav"] = str(core.TMP / f"{r['id']}.wav")
                    a = worker.ask(**q, timeout=600 if r["kind"] == "video" else 120)
                if stills:
                    got = worker.ask(**common, cmd="frames", times=sorted({t for _, ts in stills for t in ts}), timeout=300)["frames"]
                    a["stills"] = [(sid, t, min(got, key=lambda g: abs(g["t"] - t))["jpeg"]) for sid, ts in stills for t in ts]
                return a
            except Exception as e:
                return e

        heard, lost = [], []
        with ThreadPoolExecutor(4) as ex:
            for r, a in zip(rows, ex.map(native, rows)):
                if a is None:
                    continue
                if isinstance(a, Exception):
                    lost.append((r, a))
                    continue
                what = plan[r["id"]][0]
                au = a.get("audio") or {}
                if au.get("wav"):
                    wavs[au.pop("wav")] = r["id"]
                if what == "all":
                    self.save_look(c, r, a)
                if what:
                    self.save_sound(c, r, au)
                    heard.append(r)
                for sid, t, j in a.get("stills", []):
                    c.execute("INSERT OR REPLACE INTO shots VALUES(?,?,?)", (sid, t, base64.b64decode(j)))
                ok.append(r)
        if self.guard and s["use_icloud"] and any(r["sk"] == "photos" for r, _ in lost) and not guard.online():
            self.guard.offline = True
            self.guard.hold = "Waiting for the internet"
            lost = []  # not the videos' fault, so no try is used up
        for r, e in lost:
            self.fail(c, r, e)
        c.commit()
        self.stats["stages"]["look"] += round(time.time() - t, 1)
        self.check()
        if not ok:
            return
        # 2. Speech, 3. descriptions, 4. search vectors. One model in memory at a time.
        with ai.Heavy(self.halted, lambda m: self.say("Waiting", m)):
            self.say("Listening for speech", n)
            t = time.time()
            if heard:
                self.speech(c, heard, wavs)
            self.stats["stages"]["speech"] += round(time.time() - t, 1)
            self.check()

            self.say("Describing scenes", n)
            t = time.time()
            busy = c.execute(f"""SELECT 1 FROM segments s WHERE asset_id IN ({",".join(str(r["id"]) for r in ok)}) AND EXISTS(SELECT 1 FROM shots WHERE segment_id=s.id) UNION ALL
                SELECT 1 FROM transcripts WHERE asset_id IN ({",".join(str(r["id"]) for r in ok)}) AND lang!='en' AND english IS NULL AND status!='unlikely' LIMIT 1""").fetchone()
            with ai.vision() if busy else contextlib.nullcontext() as m:  # the big model is not loaded when there is nothing for it to do
                self.describe(c, m, ok)
            c.commit()
            self.stats["stages"]["describe"] += round(time.time() - t, 1)

            self.say("Preparing search", n)
            t = time.time()
            with ai.embedder() as m:
                self.vectors(c, m, [r["id"] for r in ok])
            self.stats["stages"]["search"] += round(time.time() - t, 1)
        # Whatever is still not finished counts as a try, so nothing can be picked forever.
        for r in ok:
            if (
                not c.execute(f"SELECT {DONE} FROM assets a WHERE id=?", (r["id"],)).fetchone()[0]
                and not c.execute("SELECT error FROM assets WHERE id=?", (r["id"],)).fetchone()[0]
            ):
                self.fail(c, r, "A step did not finish")
        c.commit()
        done = c.execute(
            f"SELECT kind,count(*) n FROM assets a WHERE id IN ({','.join(str(r['id']) for r in ok)}) AND {DONE} GROUP BY kind"
        ).fetchall()
        for d in done:
            self.stats[d["kind"] + "s"] += d["n"]
        self.recent.append(
            (
                time.time() - t0,
                sum(1 for r in rows if r["kind"] == "video"),
                sum(1 for r in rows if r["kind"] == "photo"),
                sum(r["duration"] or 0 for r in rows),
            )
        )
        self.check()

    def fail(self, c, r, e):
        c.execute("UPDATE assets SET attempts=attempts+1,error=?,updated=? WHERE id=?", (str(e)[:300], time.time(), r["id"]))
        self.stats["failed"] += 1

    def save_look(self, c, r, a):
        """Store what Apple's tools saw, plus the small frames for the describing step."""
        ids = core.drop_segments(c, r["id"])
        m = a.get("meta") or {}
        old = json.loads(r["meta"] or "{}")
        old.update(m)
        # iCloud hands over a small 30 fps copy. Its frame rate and codec are not the original's, so they stay unknown until the original is fetched.
        full = max(m.get("seen_w") or 0, m.get("seen_h") or 0) >= max(r["width"] or 0, r["height"] or 0) * 0.98
        c.execute(
            """UPDATE assets SET native_v=?,caption_v=0,embed_v=0,error=NULL,meta=?,updated=?,camera=coalesce(camera,?),lens=coalesce(lens,?),fps=coalesce(fps,?),codec=coalesce(codec,?),color=coalesce(color,?) WHERE id=?""",
            (
                V["native"],
                json.dumps(old),
                time.time(),
                " ".join(filter(None, [m.get("make"), m.get("model")])) or None,
                m.get("lens"),
                *((m.get("fps_seen"), m.get("seen_codec"), m.get("transfer")) if full else (None,) * 3),
                r["id"],
            ),
        )
        W, H = r["width"] or m.get("seen_w") or 1, r["height"] or m.get("seen_h") or 1
        fps = r["fps"] or (m.get("fps_seen") or 0 if full else 0)
        for i, g in enumerate(a["segments"]):
            q = moments.quality(g["sharp"], g["light"], g["clipped"], g.get("shake") if r["kind"] == "video" else 0)
            fx = g.get("focus")
            line = g.get("line") or []
            stills = g.get("frames") or [dict(t=g.get("key_time", 0), jpeg=g["jpeg"])]
            vert = horiz = None
            if fx:  # can the interesting part survive a 9:16 or 16:9 crop?
                vert = int(W * 16 <= H * 9 * 1.02 or fx[2] * W <= H * 9 / 16 * 1.1)
                horiz = int(W * 9 >= H * 16 * 0.98 or fx[3] * H <= W * 9 / 16 * 1.1)
            detail = dict(
                key_time=g.get("key_time", 0),
                focus=fx,
                face_size=g.get("face_size"),
                motion_conf=g.get("motion_conf"),
                zoom=g.get("zoom"),
                utility=g.get("utility"),
                step=g.get("step"),
                line=line,
                times=[x["t"] for x in stills],
                act=round(sum(x[moments.ACT] for x in line) / len(line), 3) if line else None,
            )
            sid = c.execute(
                """INSERT INTO segments(id,asset_id,idx,start,end,labels,text_seen,colors,people,faces,motion,speed,shake,sharp,brightness,clipped,quality,usable,slowmo,crop_vertical,crop_horizontal,confidence,appeal,detail,thumb)
                               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    ids[i] if i < len(ids) else None,
                    r["id"],
                    i,
                    g["start"],
                    g["end"],
                    json.dumps(g["labels"]),
                    g["text"][:600],
                    json.dumps(g["colors"]),
                    max([g["people"], *[x[moments.PEOPLE] for x in line]]),
                    max([g["faces"], *[x[moments.FACES] for x in line]]),
                    g.get("motion"),
                    g.get("speed"),
                    g.get("shake"),
                    g["sharp"],
                    g["light"],
                    g["clipped"],
                    q,
                    int(q >= 0.35),
                    int(fps >= 50 or bool(old.get("hfr"))),
                    vert,
                    horiz,
                    0.4,
                    g.get("appeal"),
                    json.dumps(detail, separators=(",", ":")),
                    base64.b64decode(g["thumb"]),
                ),
            ).lastrowid
            if g.get("print"):
                import numpy as np

                v = np.frombuffer(base64.b64decode(g["print"]), g["print_type"]).astype("f4")
                v = v / (np.linalg.norm(v) + 1e-9)
                c.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)", (sid, "image", v.astype("f2").tobytes()))
            c.executemany("INSERT OR REPLACE INTO shots VALUES(?,?,?)", [(sid, x["t"], base64.b64decode(x["jpeg"])) for x in stills])
        core.index_words(c, r["id"])

    def save_sound(self, c, r, au):
        ev = au.pop("events", [])
        c.execute("DELETE FROM sounds WHERE asset_id=?", (r["id"],))
        c.executemany("INSERT INTO sounds VALUES(?,?,?,?,?,?,NULL)", [(r["id"], *x) for x in squash(ev, au.get("floor_db", -60))])
        c.execute("UPDATE assets SET audio=?,sound_v=?,speech_v=0,embed_v=0 WHERE id=?", (json.dumps(au), V["sound"], r["id"]))

    def speech(self, c, rows, wavs):
        """Words with evidence, then how clean each natural sound is once we know where people talk."""
        audio = {r["id"]: json.loads(c.execute("SELECT audio FROM assets WHERE id=?", (r["id"],)).fetchone()[0] or "{}") for r in rows}
        apple = {w: max([(audio[i].get("classes") or {}).get(k, 0) for k in TALK]) for w, i in wavs.items()}
        said = ai.transcribe(sorted(wavs), apple, self.halted) if wavs else {}
        by = {i: said.get(w) for w, i in wavs.items()}
        for r in rows:
            i = r["id"]
            o = by.get(i) or dict(talk=0, parts=[], lang=None, lang_p=0, lines=[])
            au = audio[i]
            c.execute("DELETE FROM transcripts WHERE asset_id=?", (i,))
            for l in o["lines"]:
                # The same sentence in unrelated clips is a sign of a made-up line.
                if (
                    len(l["text"]) > 12
                    and l["status"] == "ok"
                    and c.execute(
                        "SELECT count(DISTINCT asset_id) FROM transcripts WHERE text=? AND asset_id!=?", (l["text"], i)
                    ).fetchone()[0]
                    >= 2
                ):
                    l.update(status="check", why="same words in several clips")
                c.execute(
                    "INSERT INTO transcripts(asset_id,start,end,text,lang,conf,vad,status,why) VALUES(?,?,?,?,?,?,?,?,?)",
                    (i, l["start"], l["end"], l["text"], o["lang"], l["conf"], l["vad"], l["status"], l["why"]),
                )
            au.update(talk=o["parts"], talk_seconds=o["talk"], lang_p=o["lang_p"])
            wind = [n for n in c.execute("SELECT start,end,conf FROM sounds WHERE asset_id=? AND name='wind_noise_microphone'", (i,))]
            for n in c.execute("SELECT rowid,* FROM sounds WHERE asset_id=?", (i,)).fetchall():
                d = max(0.1, n["end"] - n["start"])
                over = lambda a, b: max(0, min(b, n["end"]) - max(a, n["start"])) / d
                k = (
                    1
                    - (0 if n["name"] in TALK or n["name"] in moments.LAUGH else 0.6 * min(1, sum(over(a, b) for a, b in o["parts"])))
                    - (
                        0.5 * max([w["conf"] * over(w["start"], w["end"]) for w in wind], default=0)
                        if n["name"] != "wind_noise_microphone"
                        else 1
                    )
                    - min(0.5, 40 * (au.get("clipping") or 0))
                )
                c.execute("UPDATE sounds SET clean=? WHERE rowid=?", (round(max(0, k), 2), n["rowid"]))
            c.execute("UPDATE assets SET audio=?,speech_v=?,embed_v=0 WHERE id=?", (json.dumps(au), V["speech"], i))
        c.commit()

    def describe(self, c, m, rows):
        import numpy as np

        jobs, copies, last = [], [], None
        for r in sorted(rows, key=lambda r: r["created"] or 0):
            for x in c.execute(
                "SELECT s.id, v.vec FROM segments s LEFT JOIN vectors v ON v.segment_id=s.id AND v.kind='image' WHERE s.asset_id=? AND EXISTS(SELECT 1 FROM shots WHERE segment_id=s.id) ORDER BY s.idx",
                (r["id"],),
            ).fetchall():
                sid, v = x["id"], np.frombuffer(x["vec"], "f2").astype("f4") if x["vec"] else None
                jpeg = [
                    (f["t"], base64.b64encode(f["jpeg"]).decode())
                    for f in c.execute("SELECT t,jpeg FROM shots WHERE segment_id=? ORDER BY t", (sid,))
                ]
                # Burst photos: a near-identical neighbor within 90 seconds shares one description.
                if (
                    r["kind"] == "photo"
                    and v is not None
                    and last
                    and abs(r["created"] - last[2]) < 90
                    and float(np.dot(v, last[1])) > 0.93
                ):
                    copies.append((sid, last[0]))
                    continue
                jobs.append((r, sid, jpeg))
                if r["kind"] == "photo" and v is not None:
                    last = (sid, v, r["created"])

        def one(j):
            if self.halted():
                return None
            r, sid, jpeg = j
            t = time.time()
            facts = f"filmed in {r['place'] or ''} {r['country']}" if r["country"] and r["country"] != "Unknown" else ""
            for i in range(2):
                try:
                    d = ai.caption(m, jpeg, facts)
                    if self.guard and self.guard.slow:
                        self.flag.wait(time.time() - t)  # hot: rest as long as it worked
                    return d
                except Exception as e:
                    err = e
            return err

        bad = set()
        with ThreadPoolExecutor(ai.SLOTS) as ex:
            for (r, sid, _), d in zip(jobs, ex.map(one, jobs)):
                if d is None or isinstance(d, Exception):
                    bad.add(r["id"])
                    if d is not None:
                        self.fail(c, r, d)
                    continue
                self.save_caption(c, r, sid, d)
                c.execute("DELETE FROM shots WHERE segment_id=?", (sid,))
                c.commit()
        self.check()
        cols = "description,setting,environment,daytime,weather,light,shot,composition,activity,expression,landmark,tags,moods,confidence,roles,cinematic,emotion,cap_v"
        for sid, src in copies:
            c.execute(f"UPDATE segments SET ({cols},like_id)=(SELECT {cols},id FROM segments WHERE id=?) WHERE id=?", (src, sid))
            c.execute("DELETE FROM shots WHERE segment_id=?", (sid,))
            self.stats["reused"] += 1
        for r in rows:
            if r["id"] in bad:
                continue
            if c.execute("SELECT count(*)=0 OR sum(description='')>0 FROM segments WHERE asset_id=?", (r["id"],)).fetchone()[0]:
                c.execute("UPDATE assets SET native_v=0 WHERE id=?", (r["id"],))
                self.fail(c, r, "Some scenes have no description yet")
                continue
            lines = c.execute(
                "SELECT * FROM transcripts WHERE asset_id=? AND lang!='en' AND english IS NULL AND status!='unlikely' ORDER BY start",
                (r["id"],),
            ).fetchall()
            for i in range(0, len(lines), 15):
                part = lines[i : i + 15]
                try:
                    for t, e in zip(part, ai.translate(m, [t["text"] for t in part])):
                        c.execute("UPDATE transcripts SET english=? WHERE id=?", (e, t["id"]))
                except Exception:
                    pass  # the original words are still saved and searchable
            c.execute("UPDATE assets SET caption_v=? WHERE id=?", (V["caption"], r["id"]))
            moments.build(c, r["id"])
            core.index_words(c, r["id"])

    @staticmethod
    def save_caption(c, r, sid, d):
        g = c.execute("SELECT * FROM segments WHERE id=?", (sid,)).fetchone()
        detail = json.loads(g["detail"] or "{}")
        labels = json.loads(g["labels"])
        when, conf, sun = d["time"], 0.75, r["sun"]
        if d["setting"] == "outdoor" and sun is not None:  # the sun's real position checks the model's guess
            real = "night" if sun < -7 else "day" if sun > 12 else "sunrise_or_sunset"
            if when == "unclear":
                when = real
            conf += 0.15 if when == real else -0.05 if abs(sun) <= 14 else -0.25
        words = " ".join([d["description"], *d["tags"], d["environment"]]).lower()
        top = [k for k, v in labels.items() if v > 0.5]
        if top:
            conf += 0.08 if any(w in words for k in top for w in k.split("_")) else -0.08
        expr = (
            d["expression"]
            if g["faces"]
            else ("none_visible" if d["expression"] in ("neutral", "serious", "sad", "surprised") else d["expression"])
        )
        if not json.loads(r["meta"] or "{}").get("drone") and "DJI" not in (r["camera"] or ""):  # high up is not the same as a drone
            d["shot"] = "wide" if d["shot"] == "aerial" else d["shot"]
            d["tags"] = [t for t in d["tags"] if "aerial" not in t.lower() and "drone" not in t.lower()] or ["view"]
            for k in ("description", "action"):
                d[k] = re.sub(r"\b(a|A)n (?:aerial|drone) (?=view|shot|perspective)", r"\1 high ", d.get(k) or "")
                d[k] = re.sub(r"\b(?:Aerial|Drone) (?=view|shot|perspective)", "High ", d[k])
                d[k] = re.sub(r"\b(?:aerial|drone) (?=view|shot|perspective)", "", d[k])
        move, said = g["motion"], (d.get("action") or "").lower()
        if (move == "pull out" and re.search(r"zooms? in|moves? (?:slowly )?closer|to a (?:tight )?close-up", said)) or (
            move == "push in" and re.search(r"zooms? out|pulls? (?:back|out|away)", said)
        ):
            move = "unclear"  # the measurement and the pictures disagree, so claim neither
        for k in ("description", "action"):
            d[k] = moments.direction(d.get(k) or "", g["motion"])
        laughing = c.execute(
            f"SELECT 1 FROM sounds WHERE asset_id=? AND conf>=.5 AND name IN ({','.join('?' * len(moments.LAUGH))}) AND end>? AND start<?",
            (r["id"], *moments.LAUGH, g["start"], g["end"]),
        ).fetchone()
        detail.update(moment=d.get("moment"), interest=d["interest"], feeling=d["feeling"])
        cine = moments.cinematic(g["appeal"], d["interest"], d["light"], when, g["brightness"])
        if detail.get("utility") and cine is not None:
            cine = round(cine * 0.5, 2)  # screens, receipts, documents
        c.execute(
            """UPDATE segments SET motion=?,description=?,action=?,setting=?,environment=?,daytime=?,weather=?,light=?,shot=?,activity=?,expression=?,landmark=?,tags=?,moods=?,confidence=?,roles=?,cinematic=?,emotion=?,detail=?,cap_v=? WHERE id=?""",
            (
                move,
                d["description"].strip(),
                d.get("action", "").strip(),
                d["setting"],
                d["environment"],
                when,
                d["weather"],
                d["light"],
                d["shot"],
                d["activity"],
                expr,
                d["landmark"].strip(),
                json.dumps([t.lower() for t in d["tags"]]),
                json.dumps([t.lower() for t in d["moods"]]),
                round(min(0.95, max(0.2, conf)), 2),
                json.dumps(moments.roles(d["roles"], d["shot"], g["people"] > 0, expr, bool(laughing), cine, when, move)),
                cine,
                moments.emotion(d["feeling"], expr, laughing),
                json.dumps(detail, separators=(",", ":")),
                V["caption"],
                sid,
            ),
        )

    def closer(self, c, s, worker, ids):
        """The slow, detailed look for clips somebody picked. Up to eight frames per scene."""
        rows = c.execute(
            f"SELECT a.*, s.kind sk, s.path spath FROM assets a JOIN sources s ON s.id=a.source_id WHERE a.kind='video' AND a.missing=0 AND a.caption_v>0 AND a.id IN ({','.join(str(int(i)) for i in ids)})"
        ).fetchall()
        with ai.Heavy(self.flag.is_set, lambda m: self.say("Waiting", m)), ai.vision(2) as m:
            for n, r in enumerate(rows):
                self.check()
                self.say("Looking closer", f"{n + 1} of {len(rows)}")
                segs = c.execute("SELECT * FROM segments WHERE asset_id=? AND basic=0 ORDER BY idx LIMIT 8", (r["id"],)).fetchall()
                want = {}
                for g in segs:
                    k = min(8, max(3, round((g["end"] - g["start"]) / 1.2) + 1))
                    d = g["end"] - g["start"]
                    want[g["id"]] = [round(g["start"] + d * (i + 0.5) / k, 2) for i in range(k)]
                try:
                    got = worker.ask(
                        cmd="frames",
                        video=True,
                        network=s["use_icloud"],
                        side=576,
                        times=[t for v in want.values() for t in v],
                        timeout=300,
                        **(dict(id=r["ref"]) if r["sk"] == "photos" else dict(path=str(Path(r["spath"]) / r["ref"]))),
                    )["frames"]

                    def one(g):
                        fr = [(t, min(got, key=lambda x: abs(x["t"] - t))["jpeg"]) for t in want[g["id"]]]
                        return ai.closer(
                            m, fr, f"filmed in {r['place'] or ''} {r['country']}" if r["country"] and r["country"] != "Unknown" else ""
                        )

                    with ThreadPoolExecutor(2) as ex:
                        ans = list(ex.map(one, segs))
                except (RuntimeError, TimeoutError, ValueError) as e:
                    self.fail(c, r, e)
                    c.commit()
                    continue
                c.execute("DELETE FROM moments WHERE asset_id=? AND (tier=3 OR kind NOT IN ('steady_shot','laughter'))", (r["id"],))
                for g, o in zip(segs, ans):
                    ts = want[g["id"]]
                    half = (ts[1] - ts[0]) / 2
                    at = lambda x: (
                        round(max(g["start"], ts[min(x["first"], x["last"]) - 1] - half), 1),
                        round(min(g["end"], ts[max(x["first"], x["last"]) - 1] + half), 1),
                    )
                    steps = []
                    turn = lambda t: moments.direction(t, g["motion"])
                    for x in o["steps"]:
                        a, b = at(x)
                        what = turn(x["what"])
                        if steps and steps[-1]["what"] == what:
                            steps[-1]["end"] = b  # the same thing going on is one step
                        else:
                            steps.append(dict(start=a, end=b, what=what))
                    d = json.loads(g["detail"] or "{}")
                    d["closer"] = dict(
                        opening=turn(o["opening"]),
                        steps=steps,
                        closing=turn(o["closing"]),
                        together=turn(o["together"]),
                        unsure=o["unsure"],
                        sure=o["sure"],
                        margin=round(half, 1),
                    )
                    c.execute("UPDATE segments SET detail=? WHERE id=?", (json.dumps(d, separators=(",", ":")), g["id"]))
                    for x in o["moments"]:
                        a, b = at(x)
                        a, b = (a, b) if b - a >= 1.5 else (max(0, a - 0.5), min(r["duration"], b + 0.5))
                        near = [v["what"] for v in steps if v["end"] > a and v["start"] < b]
                        c.execute(
                            "INSERT INTO moments(asset_id,segment_id,start,end,kind,what,why,quality,cinematic,confidence,margin,tier) VALUES(?,?,?,?,?,?,?,?,?,?,?,3)",
                            (
                                r["id"],
                                g["id"],
                                a,
                                b,
                                x["kind"],
                                " ".join(near)[:300] or g["description"],
                                x["why"],
                                g["quality"],
                                g["cinematic"],
                                round(0.35 + 0.1 * o["sure"], 2),
                                round(half, 1),
                            ),
                        )
                c.execute("UPDATE assets SET deep_v=1 WHERE id=?", (r["id"],))
                core.index_words(c, r["id"])
                c.commit()
        with ai.embedder() as m:
            self.vectors(c, m, [r["id"] for r in rows])

    def vectors(self, c, m, ids):
        todo, talk = [], []
        for i in ids:
            a = c.execute("SELECT * FROM assets WHERE id=?", (i,)).fetchone()
            if a["caption_v"] < V["caption"]:
                continue
            lines = c.execute("SELECT * FROM transcripts WHERE asset_id=? AND status='ok'", (i,)).fetchall()
            noise = c.execute("SELECT name,start,end FROM sounds WHERE asset_id=? AND conf>=.6", (i,)).fetchall()
            c.execute("DELETE FROM vectors WHERE kind='said' AND segment_id IN (SELECT id FROM segments WHERE asset_id=?)", (i,))
            for s in c.execute("SELECT * FROM segments WHERE asset_id=?", (i,)).fetchall():
                said = " ".join(t["english"] or t["text"] for t in lines if t["end"] > s["start"] and t["start"] < s["end"])[:400]
                sounds = " ".join(sorted({core.plain(n["name"]) for n in noise if n["end"] > s["start"] and n["start"] < s["end"]}))
                todo.append(
                    (
                        i,
                        s["id"],
                        ". ".join(
                            filter(
                                None,
                                [
                                    s["description"],
                                    s["action"],
                                    s["activity"],
                                    (s["environment"] or "").replace("_", " "),
                                    (s["daytime"] or "").replace("_", " "),
                                    s["light"],
                                    s["motion"],
                                    "mood: " + ", ".join(json.loads(s["moods"])),
                                    "good for: " + ", ".join(core.plain(x) for x in json.loads(s["roles"])),
                                    a["place"] or a["country"],
                                    "sounds: " + sounds if sounds else "",
                                    "speech: " + said if said else "",
                                ],
                            )
                        ),
                    )
                )
                if said:
                    talk.append((s["id"], said))
        for k in range(0, len(talk), 16):  # speech also gets its own meaning search
            for (sid, _), v in zip(talk[k : k + 16], ai.embed(m, [x[1] for x in talk[k : k + 16]])):
                c.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)", (sid, "said", v.astype("f2").tobytes()))
        for k in range(0, len(todo), 16):
            part = todo[k : k + 16]
            for (_, sid, _), v in zip(part, ai.embed(m, [t[2] for t in part])):
                c.execute("INSERT OR REPLACE INTO vectors VALUES(?,?,?)", (sid, "text", v.astype("f2").tobytes()))
        c.executemany("UPDATE assets SET embed_v=?,attempts=0,error=NULL WHERE id=?", [(V["embed"], i) for i in {t[0] for t in todo}])
        c.commit()

    # ---- dashboard ----
    def status(self):
        c = core.db()
        s = core.settings()
        w = scope_sql(s)
        n = c.execute(f"""SELECT count(*) total, sum({DONE}) done, sum(NOT({DONE}) AND a.attempts>={MAX_TRIES}) failed, sum(NOT({DONE}) AND a.error IS NOT NULL AND a.attempts<{MAX_TRIES}) retrying,
            sum(NOT({DONE}) AND a.attempts<{MAX_TRIES} AND kind='video') videos_left, sum(NOT({DONE}) AND a.attempts<{MAX_TRIES} AND kind='photo') photos_left FROM assets a WHERE {w}""").fetchone()
        n = {k: n[k] or 0 for k in n.keys()}
        deep = c.execute("SELECT count(*) FROM assets WHERE deep_v>0 AND missing=0").fetchone()[0]
        found = c.execute("SELECT count(*) FROM assets WHERE missing=0").fetchone()[0]
        rate, eta = self.pace(c, n)
        return dict(
            state=self.state,
            stage=self.stage,
            message=self.message,
            discovered=found,
            in_scope=n["total"],
            cataloged=n["done"],
            waiting=n["videos_left"] + n["photos_left"],
            videos_left=n["videos_left"],
            photos_left=n["photos_left"],
            deep=deep,
            failed=n["failed"],
            retrying=n["retrying"],
            basic=c.execute("SELECT count(DISTINCT asset_id) FROM segments").fetchone()[0],
            db_bytes=sum(f.stat().st_size for f in core.DATA.glob("catalog.sqlite*")),
            tmp_bytes=core.size_of(core.TMP),
            free_gb=round(core.free_gb(), 1),
            per_minute=rate,
            eta_seconds=eta,
            mac=self.guard.report() if self.guard else None,
            run={k: v for k, v in self.stats.items()},
            sources=[
                dict(r)
                for r in c.execute(
                    """SELECT s.*, (SELECT count(*) FROM assets a WHERE a.source_id=s.id AND a.missing=0) items FROM sources s"""
                )
            ],
            settings=s,
        )

    def pace(self, c, n):
        rec = list(self.recent)[-12:]
        sec = sum(r[0] for r in rec)
        v = sum(r[1] for r in rec)
        p = sum(r[2] for r in rec)
        if not sec:
            return None, None
        # Measured time per item so far. Videos cost more, so photos-only or video-only history is scaled by the benchmark ratio.
        unit = sec / (v * 2.2 + p)
        return round((v + p) / sec * 60, 1), round(unit * (n["videos_left"] * 2.2 + n["photos_left"]))


def squash(ev, floor):
    """Per-window sound labels become (name, start, end, confidence, decibels over the clip's quiet level)."""
    out, open_ = [], {}
    for t, name, conf, db in ev:
        o = open_.get(name)
        if o and t - o[2] <= 1.6:
            o[2] = round(t + 1.5, 1)
            o[3] = max(o[3], conf)
            o[4] = max(o[4], round(db - floor, 1))
        else:
            o = open_[name] = [name, round(max(0, t), 1), round(t + 1.5, 1), conf, round(db - floor, 1)]
            out.append(o)
    return sorted(out, key=lambda x: -x[3])[:40]


def exif(files):
    if not files:
        return {}
    tool = next((p for p in ("/opt/homebrew/bin/exiftool", "/usr/local/bin/exiftool") if Path(p).exists()), None)
    if not tool:
        return {}
    r = subprocess.run(
        [tool, "-j", "-n", "-G1", "-api", "QuickTimeUTC", "-api", "LargeFileSupport=1", "-charset", "filename=utf8", "-@", "-"],
        input="\n".join(files),
        capture_output=True,
        text=True,
    )
    return {d["SourceFile"]: d for d in json.loads(r.stdout or "[]")}


def technical(m, f=None):
    """Pick the useful facts out of ExifTool's output."""
    flat = {}
    for k, v in m.items():
        flat.setdefault(k.split(":")[-1], v)

    def g(*names):
        return next((flat[n] for n in names if flat.get(n) not in (None, "", 0)), None)

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    w, h = g("ImageWidth", "ExifImageWidth"), g("ImageHeight", "ExifImageHeight")
    if num(flat.get("Rotation")) in (90, 270) or (flat.get("Orientation") in (5, 6, 7, 8)):
        w, h = h, w
    created = None
    for name in ("SubSecDateTimeOriginal", "CreationDate", "DateTimeOriginal", "CreateDate", "MediaCreateDate"):
        x = re.match(r"(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)(?:\.\d+)?\s*(Z|[+-]\d\d:\d\d)?", str(flat.get(name) or ""))
        if x and int(x[1]) > 1980:
            import datetime

            z = x[7] or flat.get("OffsetTimeOriginal")
            t = datetime.datetime(*map(int, x.groups()[:6]))
            t = t.replace(tzinfo=datetime.UTC) if z == "Z" else datetime.datetime.fromisoformat(t.isoformat() + z) if z else t.astimezone()
            created = t.timestamp()
            break
    lat, lon = num(g("GPSLatitude")), num(g("GPSLongitude"))
    extra = {
        k: flat[k]
        for k in (
            "ExposureTime",
            "FNumber",
            "ISO",
            "FocalLength",
            "FocalLengthIn35mmFormat",
            "WhiteBalance",
            "ProfileDescription",
            "ColorSpaceTags",
            "TransferCharacteristics",
            "ColorPrimaries",
            "Software",
            "GimbalPitchDegree",
            "FlightYawDegree",
            "RelativeAltitude",
            "AbsoluteAltitude",
        )
        if flat.get(k) not in (None, "")
    }
    out = dict(
        lat=lat,
        lon=lon,
        alt=num(g("GPSAltitude")),
        duration=num(g("Duration", "MediaDuration", "TrackDuration")) or 0,
        width=int(w) if w else None,
        height=int(h) if h else None,
        fps=round(num(g("VideoFrameRate")) or 0, 3) or None,
        camera=" ".join(str(x) for x in (g("Make"), g("Model")) if x) or None,
        lens=g("LensModel", "LensID", "CameraLensModel-eng"),
        codec=g("CompressorID", "FileType"),
        bitrate=int(num(g("AvgBitrate")) or 0) or None,
        color=str(g("TransferCharacteristics", "ColorProfiles", "ColorSpace") or "") or None,
        created=created,
    )
    srt = f and next((f.with_suffix(e) for e in (".SRT", ".srt") if f.with_suffix(e).exists()), None)
    if srt:
        t = telemetry(srt)
        if t:
            extra["drone"] = t
            out["lat"], out["lon"] = out["lat"] or t.get("lat"), out["lon"] or t.get("lon")
            out["alt"] = out["alt"] or t.get("abs_alt")
    out["meta"] = json.dumps(extra)
    return {k: v for k, v in out.items() if v is not None}


def telemetry(srt):
    """DJI writes flight data as subtitles next to the video."""
    text = srt.read_text(errors="ignore")

    def every(pat):
        return [float(x) for x in re.findall(pat, text)]

    lat, lon = every(r"\[?latitude ?: ?([-\d.]+)"), every(r"\[?longt?itude ?: ?([-\d.]+)")
    rel, ab = every(r"rel_alt: ?([-\d.]+)"), every(r"abs_alt: ?([-\d.]+)")
    if not lat or not lon:
        return None
    d = dict(lat=lat[0], lon=lon[0], end_lat=lat[-1], end_lon=lon[-1], samples=len(lat))
    if rel:
        d.update(height_min=min(rel), height_max=max(rel))
    if ab:
        d["abs_alt"] = ab[0]
    iso = every(r"iso ?: ?(\d+)")
    if iso:
        d["iso"] = iso[0]
    return d
