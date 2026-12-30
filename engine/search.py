"""Search for people and assistants: exact facts, words and meaning, merged into one short ranked list. Only ever reads the catalog."""

import json
import os
import re
import threading
import time
import numpy as np
import ai
import core
import moments

MONTHS = "january february march april may june july august september october november december".split()
STOP = set(
    """find me my best show get all any some the a an of in on at to from with without and or for including include footage video videos clip clips photo photos picture pictures moment moments shot shots scene scenes please i we you is are was were
that this near around during particular involving everything said say about subject taken filmed very really great good nice slow movement movements camera suitable where somebody someone who talks talking somewhere entire whole trip visually distinct different varied
it its because poor low bad technical technically quality score scores has have had beautiful cinematic stunning breathtaking gorgeous striking use used using followed by then same location am be being where when which there their they something anything 4k reels reel instagram tiktok shorts vertical horizontal portrait sound sounds audio clean clear""".split()
)
TIME = {
    "night": "night",
    "nighttime": "night",
    "nightlife": "night",
    "evening": "night",
    "daytime": "day",
    "sunset": "sunrise_or_sunset",
    "sunsets": "sunrise_or_sunset",
    "sunrise": "sunrise_or_sunset",
    "golden hour": "sunrise_or_sunset",
}

# Apple's plain labels use other words than people do. These help items that only have labels so far.
ALIKE = dict(
    greenery="foliage grass plant forest tree hill",
    nature="foliage grass forest hill mountain water_body",
    mountains="hill mountain",
    mountain="hill mountain",
    rice="rice_field",
    waterfalls="waterfall",
    ocean="sea water_body beach",
    sea="ocean water_body",
    water="water_body river lake ocean",
    city="skyscraper building street",
    nightlife="night_sky",
    lights="light",
    celebration="party celebration fireworks",
    food="food plate tableware",
    motorbike="motorcycle",
    scooter="motorcycle",
    sunset="sunset_sunrise",
    sunsets="sunset_sunrise",
    sunrise="sunset_sunrise",
    boat="watercraft rowboat",
    boats="watercraft rowboat",
    funny="laughing laughter smiling",
    laughing="laughter smiling chuckle",
    reacting="reaction laughter surprised",
    arriving="arrive arrived reached",
    destination="here place",
)
ROLE = {
    r"ending|closing|finale|final shot|finish|outro": ["closing", "reflection"],
    r"opening|hook|intro|introduction|start with": ["opening_hook", "establishing"],
    r"establishing": ["establishing"],
    r"funny|humou?r|comic|comedy|hilarious": ["funny", "reaction"],
    r"emotional|touching|moving moment|heartfelt": ["emotional", "human_moment"],
    r"b-?roll": ["b_roll"],
    r"details?|close-?ups?": ["detail"],
    r"journey|travell?ing|on the road": ["journey"],
    r"reveals?": ["reveal"],
    r"personal|authentic|candid|human": ["human_moment"],
    r"transitions?": ["transition"],
    r"reflective|calm ending": ["reflection"],
    r"climax": ["climax"],
}
HEAR = {
    "engine": "engine engine_idling engine_accelerating_revving engine_starting motorcycle car_passing_by truck lawn_mower",
    "motorcycle": "motorcycle engine engine_idling engine_accelerating_revving",
    "motorbike": "motorcycle engine engine_idling engine_accelerating_revving",
    "car": "car_passing_by engine traffic_noise car_horn",
    "traffic": "traffic_noise car_passing_by car_horn bus truck",
    "waves": "sea_waves ocean",
    "ocean": "ocean sea_waves",
    "waterfall": "waterfall water stream_burbling",
    "water": "water stream_burbling waterfall ocean sea_waves liquid_splashing liquid_trickle_dribble",
    "river": "stream_burbling water",
    "stream": "stream_burbling water",
    "rain": "rain raindrop thunder thunderstorm",
    "wind": "wind wind_rustling_leaves",
    "birds": "bird bird_vocalization bird_chirp_tweet bird_squawk rooster_crow crow_caw",
    "bird": "bird bird_vocalization bird_chirp_tweet bird_squawk",
    "insects": "insect cricket_chirp bee_buzz",
    "jungle": "insect cricket_chirp bird bird_vocalization bird_chirp_tweet frog frog_croak",
    "nature": "bird bird_vocalization bird_chirp_tweet insect cricket_chirp water stream_burbling wind_rustling_leaves sea_waves",
    "airplane": "airplane aircraft",
    "plane": "airplane aircraft",
    "boat": "boat_water_vehicle rowboat_canoe_kayak motorboat_speedboat sailing",
    "footsteps": "person_walking footsteps person_running person_shuffling",
    "market": "crowd chatter babble",
    "crowd": "crowd chatter babble cheering",
    "crowds": "crowd chatter babble cheering",
    "restaurant": "chatter dishes_pots_pans cutlery_silverware babble frying_food",
    "laughter": " ".join(moments.LAUGH),
    "laughing": " ".join(moments.LAUGH),
    "applause": "applause clapping cheering",
    "conversation": "speech chatter babble",
    "music": "music singing drum guitar plucked_string_instrument",
    "train": "train rail_transport railroad_car",
    "quiet": "",
    "silence": "",
}
PEOPLE = '"people" OR "adult" OR "person" OR "crowd" OR "child" OR "baby" OR "man" OR "woman"'
# Filters that come from looking at the picture. Items that were not fully read yet have no answer, so they stay in, lower down and marked.
SEEN = ("setting", "environment", "weather", "shot", "light")


class Embedder:
    """Keeps the small text model warm for a minute, then lets it go."""

    def __init__(self):
        self.lock, self.m, self.timer = threading.Lock(), None, None

    def __call__(self, text):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            if self.m is None or self.m.p.poll() is not None:
                self.m = ai.embedder().__enter__()
            try:
                return ai.embed(self.m, [text], query=True)[0]
            finally:
                self.timer = threading.Timer(60, self.close)
                self.timer.daemon = True
                self.timer.start()

    def close(self):
        with self.lock:
            if self.m:
                self.m.__exit__()
                self.m = None


embed_query = Embedder()


def stamp():
    return tuple(
        (s.st_mtime_ns, s.st_size) for s in (os.stat(p) if os.path.exists(p) else os.stat("/") for p in (core.DB, str(core.DB) + "-wal"))
    )


class Vectors:
    def __init__(self, kind):
        self.kind, self.stamp, self.ids, self.m, self.lock = kind, None, None, None, threading.Lock()

    def get(self):
        with self.lock:
            now = stamp()
            if now != self.stamp:
                rows = core.db().execute("SELECT segment_id, vec FROM vectors WHERE kind=?", (self.kind,)).fetchall()
                self.ids = np.array([r[0] for r in rows], "i8")
                self.m = np.frombuffer(b"".join(r[1] for r in rows), "f2").reshape(len(rows), -1) if rows else np.zeros((0, 768), "f2")
                self.stamp = now
                self.at = {k: i for i, k in enumerate(self.ids.tolist())}
            return self.ids, self.m

    def rank(self, v):
        ids, m = self.get()
        s = np.empty(len(ids), "f4")
        for i in range(0, len(ids), 8192):
            s[i : i + 8192] = m[i : i + 8192].astype("f4") @ v
        return dict(zip(ids.tolist(), s.tolist()))

    def one(self, sid):
        self.get()
        i = self.at.get(sid)
        return self.m[i].astype("f4") if i is not None else None


text_vec, image_vec, said_vec = Vectors("text"), Vectors("image"), Vectors("said")


def yes(x):
    return x in (True, "true", "True", "1", 1)


def _list(x):
    return [x] if isinstance(x, str) else list(x or [])


def quote(w):
    return '"' + str(w).replace('"', "") + '"'


def hear(words):
    """Plain sound words to the names Apple's sound check uses."""
    out = []
    for w in _list(words):
        w = w.lower().strip()
        out += (
            HEAR.get(w, HEAR.get(w.rstrip("s"), "")).split()
            or [
                r[0]
                for r in core.db().execute("SELECT DISTINCT name FROM sounds WHERE name LIKE ?", (f"%{w.rstrip('s').replace(' ', '_')}%",))
            ]
            or [w.replace(" ", "_")]
        )
    return list(dict.fromkeys(out))


def understand(q, f):
    """Pull obvious filters out of plain words. Whatever was understood is reported back, so the caller can correct it."""
    low = " " + re.sub(r"[^\w\s'-]", " ", q.lower()) + " "
    got = {}
    neg = [
        x
        for m in re.finditer(
            r"\b(?:without|excluding|exclude|except|but not|not|no|avoid)\s+(?:any\s+|the\s+)?([\w-]+)(?:\s+(?:or|and)\s+(?:any\s+)?([\w-]+))?",
            low,
        )
        for x in m.groups()
        if x
    ]
    low = re.sub(
        r"\b(?:without|excluding|exclude|except|but not|not|no|avoid)\s+(?:any\s+|the\s+)?[\w-]+(?:\s+(?:or|and)\s+(?:any\s+)?[\w-]+)?",
        " ",
        low,
    )
    if {"people", "person", "anyone", "humans"} & set(neg):
        neg = [n for n in neg if n not in ("people", "person", "anyone", "humans")]
        f.get("people") is None and got.update(people=False)
    if neg:
        got["exclude"] = neg
    if not f.get("place"):
        names = {
            r[0]
            for r in core.db().execute(
                "SELECT DISTINCT country FROM assets WHERE country IS NOT NULL UNION SELECT DISTINCT replace(place,'near ','') FROM assets WHERE place IS NOT NULL"
            )
        }
        hit = [n for n in names if n and f" {n.lower()} " in low]
        if hit:
            got["place"] = sorted(hit, key=len)[-1]
            low = low.replace(got["place"].lower(), " ")
    if not f.get("daytime"):
        t = [v for k, v in TIME.items() if f" {k} " in low]
        if t:
            got["daytime"] = t[0]
    if not f.get("kind"):
        v, p = bool(re.search(r"\b(footage|videos?|clips?|reels?)\b", low)), bool(re.search(r"\b(photos?|pictures?)\b", low))
        if v != p:
            got["kind"] = "video" if v else "photo"
    if not f.get("speed") and "slow motion" not in low:
        if re.search(r"\bslow\b[\w\s]{0,12}\b(camera|movements?|pans?|moving)\b", low):
            got["speed"] = "slow"
        elif re.search(r"\bfast\b[\w\s]{0,12}\b(camera|movements?|pans?|moving|motion)\b", low):
            got["speed"] = "fast"
    if re.search(r"\bslow[- ]motion\b", low) and f.get("slowmo") is None:
        got["slowmo"] = True
        low = re.sub(r"slow[- ]motion", " ", low)
    if f.get("vertical") is None and re.search(r"\b(vertical|reels?|tiktok|shorts|9:16|portrait orientation)\b", low):
        got["vertical"] = True
    if f.get("min_width") is None and re.search(r"\b4k\b", low):
        got["min_width"] = 3840
    if not f.get("sound"):
        m = re.search(r"\b(clean |clear |natural )?([a-z]+) (?:sounds?|audio|noise)\b|\bsounds? of (?:a |the )?([a-z]+)", low)
        w = m and (m[2] or m[3])
        if w and w not in ("natural", "clean", "clear", "good", "background", "ambient", "the", "with"):
            got["sound"] = w
            low = low.replace(m[0], " ")
            if m[1] and m[1].strip() != "natural":
                got["clean"] = True
    if not f.get("sort"):
        if re.search(r"\b(poor|low|bad)\s+(?:technical\s+)?(quality|scores?|technical)", low):
            got["sort"] = "cinematic"
            got["max_quality"] = 0.75
        elif re.search(r"\b(cinematic|beautiful|stunning|breathtaking|gorgeous|striking|visually)\b", low):
            got["lean"] = "cinematic"
        elif re.search(r"\bbest\b", low):
            got["lean"] = "best"
    if f.get("diverse") is None and re.search(r"\b(distinct|varied|variety|different|diverse|repetitive)\b", " " + q.lower() + " "):
        got["diverse"] = True
    m = re.search(
        r"\b(?:somebody|someone|anyone|people|person|we|i|he|she|they|me|friends?)\s+(?:is |are |am )?(?:talk|speak|say|mention|discuss|tell)(?:s|ing|ying)?\s+(?:about |of |that )?(.+)",
        low,
    )
    if m and m[1].strip():
        got["spoken"] = " ".join(m[1].split())
        low = m[1] + " "
    if not f.get("role"):
        r = [x for k, v in ROLE.items() if re.search(rf"\b(?:{k})\b", low) for x in v]
        if r:
            got["lean_role"] = list(dict.fromkeys(r))
    if not f.get("date_from"):
        m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(20\d\d)\b", low)
        if m:
            k, y = MONTHS.index(m[1]) + 1, int(m[2])
            got["date_from"], got["date_to"] = f"{y}-{k:02}-01", f"{y}-{k:02}-31"
            low = low.replace(m[0], " ")
        else:
            m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", q)
            if m:
                got["date_from"] = got["date_to"] = m[0]
                low = low.replace(m[0], " ")
    words = [w for w in re.findall(r"[\w'-]+", low) if w not in STOP and len(w) > 1]
    return got, words, " ".join(low.split())


KNOWN = set(
    "date_from date_to place kind event near daytime mood role motion speed min_quality max_quality min_cinematic min_emotion people vertical min_width slowmo favorite min_seconds max_seconds sound clean exclude complete diverse sort lean lean_role".split()
) | set(SEEN)


def find(query="", **f):
    """The shared core: every matching segment with its score. Returns (scores, rows, understood filters, words, note)."""
    if set(f) - KNOWN:
        raise ValueError(f"Unknown filter: {', '.join(sorted(set(f) - KNOWN))}")
    c = core.db()
    f = {k: v for k, v in f.items() if v not in (None, "", [])}
    got, words, text = understand(query, f) if query else ({}, [], "")
    ex = _list(f.pop("exclude", None)) + got.pop("exclude", [])
    f = {**got, **f}
    w, args, _strict = ["a.missing=0", "a.screenshot=0"], [], []

    def add(sql, *v):
        w.append(sql)
        args.extend(v)

    def seen(sql, *v):  # an unread item can't be judged on this, so it is allowed through and marked
        add(f"({sql} OR s.basic=1)" if not yes(f.get("complete")) else sql, *v)

    if yes(f.get("complete")):
        add("s.basic=0")
    if f.get("date_from"):
        add("a.day>=?", f["date_from"])
    if f.get("date_to"):
        add("a.day<=?", f["date_to"])
    if f.get("place"):
        add("(a.country LIKE ? OR a.place LIKE ?)", *[f"%{f['place']}%"] * 2)
    if f.get("kind"):
        add("a.kind=?", f["kind"])
    if f.get("event"):
        add("a.event_id=?", int(f["event"]))
    if f.get("near"):  # the same outing, or within two kilometers
        n = c.execute(
            "SELECT a.lat,a.lon,a.event_id FROM segments s JOIN assets a ON a.id=s.asset_id WHERE s.id=?", (int(f["near"]),)
        ).fetchone()
        if not n:
            raise KeyError("No such clip")
        add(
            "(a.event_id=? OR (a.lat BETWEEN ? AND ? AND a.lon BETWEEN ? AND ?))",
            n["event_id"],
            *((n["lat"] - 0.018, n["lat"] + 0.018, n["lon"] - 0.02, n["lon"] + 0.02) if n["lat"] is not None else (1, 0, 1, 0)),
        )
    if f.get("daytime"):  # for items without a description the real height of the sun answers this
        v = _list(f["daytime"])
        sun = dict(night="a.sun<-6", day="a.sun>4", sunrise_or_sunset="a.sun BETWEEN -7 AND 10")
        add(
            f"(s.daytime IN ({','.join('?' * len(v))}) OR (s.basic=1 AND (a.sun IS NULL OR {' OR '.join(sun[x] for x in v if x in sun) or '0'})))",
            *v,
        )
    for k in SEEN:
        if f.get(k):
            v = _list(f[k])
            seen(f"s.{k} IN ({','.join('?' * len(v))})", *v)
    if f.get("mood"):
        v = _list(f["mood"])
        seen("(" + " OR ".join("s.moods LIKE ?" for _ in v) + ")", *[f'%"{m.lower()}%' for m in v])
    if f.get("role"):
        v = _list(f["role"])
        seen("(" + " OR ".join("s.roles LIKE ?" for _ in v) + ")", *[f'%"{m.lower()}"%' for m in v])
    if f.get("motion"):
        seen("s.motion LIKE ?", f"%{f['motion']}%")
    if f.get("speed") == "slow":
        add("a.kind='video'")
        seen("s.speed<0.2 AND s.shake<0.15")
    if f.get("speed") == "fast":
        add("a.kind='video'")
        seen("s.speed>=0.4")
    for k, col, op in (
        ("min_quality", "quality", ">="),
        ("max_quality", "quality", "<="),
        ("min_cinematic", "cinematic", ">="),
        ("min_emotion", "emotion", ">="),
    ):
        if f.get(k) is not None:
            seen(f"s.{col}{op}?", float(f[k]))
    if f.get("people") is not None:
        sql = (
            "s.id IN (SELECT rowid FROM words WHERE words MATCH 'seen:(" + PEOPLE + ")')"
        )  # found by Apple's detector, or named in the description or labels
        add(f"(s.people>0 OR {sql})" if yes(f["people"]) else f"(s.people=0 AND NOT {sql})")
    if f.get("vertical") is not None:
        add("a.height>a.width" if yes(f["vertical"]) else "a.width>=a.height")
    if f.get("min_width"):
        add("max(a.width,a.height)>=?", int(f["min_width"]))
    if f.get("slowmo"):
        add("(s.slowmo=1 OR a.fps>=50 OR a.meta LIKE '%\"hfr\": true%')")
    if f.get("favorite"):
        add("a.favorite=1")
    if f.get("min_seconds"):
        add("a.duration>=?", float(f["min_seconds"]))
        seen("(s.end-s.start)>=?", float(f["min_seconds"]))
    if f.get("max_seconds"):
        add("a.duration<=?", float(f["max_seconds"]))
    if f.get("sound"):
        names = hear(f["sound"])
        add("a.kind='video'")
        seen(
            f"EXISTS(SELECT 1 FROM sounds n WHERE n.asset_id=a.id AND n.end>s.start AND n.start<s.end AND n.conf>=.4 AND n.name IN ({','.join('?' * len(names))})"
            + (" AND n.clean>=.6)" if f.get("clean") else ")"),
            *names,
        )
    rows = {
        r[0]: r
        for r in c.execute(
            f"""SELECT s.id,s.asset_id,s.basic,s.quality,s.cinematic,s.emotion,s.usable,a.created,a.favorite,a.event_id,a.duration,a.width,a.height,CASE WHEN s.basic=0 THEN s.roles END roles FROM segments s JOIN assets a ON a.id=s.asset_id WHERE {" AND ".join(w)}""",
            args,
        )
    }
    if ex:
        bad = {r[0] for r in c.execute("SELECT rowid FROM words WHERE words MATCH ?", (" OR ".join(quote(x) for x in ex),))}
        rows = {k: r for k, r in rows.items() if k not in bad}
    score = {k: 0.0 for k in rows}
    note = None
    lean = set(f.get("lean_role") or [])
    if words:
        more = [quote(x.replace("_", " ")) for x0 in words for x in ALIKE.get(x0, "").split()]
        hits = c.execute(
            "SELECT rowid, bm25(words,1,2.5,1.5,1.5) b FROM words WHERE words MATCH ? ORDER BY b LIMIT 6000",
            (" OR ".join([quote(x) for x in words] + more),),
        ).fetchall()
        for n, r in enumerate([h for h in hits if h[0] in rows]):
            score[r[0]] += (
                1 / (40 + n) * (0.25 + 0.75 * r[1] / (hits[0][1] or -1))
            )  # one common word is a weaker match than several, or a rare one
        try:
            if len(text_vec.get()[0]):
                sims = text_vec.rank(embed_query(text[:1000] or query[:1000]))
                good = sorted((k for k in sims if k in rows), key=lambda k: -sims[k])
                top = sims[good[0]] if good else 0
                for n, k in enumerate(good[:3000]):
                    if sims[k] > top - 0.16:
                        score[k] += (
                            1.6 / (40 + n) * min(1, max(0.03, (sims[k] - 0.6) / 0.12))
                        )  # unrelated text still scores about 0.6 with this model
        except Exception as e:
            note = "Meaning search was unavailable, so only words were matched: " + str(e)[:120]
        if got.get("spoken"):  # "somebody talks about ...": what was said counts most
            told = [x["id"] for x in speech(got["spoken"], limit=40)["results"] if x["id"] in rows]
            for n, k in enumerate(told):
                score[k] += 0.06 / (1 + 0.15 * n)
            if not told:
                note = "No trusted speech matches this. These only look related. search_speech with include_uncertain also shows doubtful lines."
        if lean:
            for k, r in rows.items():
                if not r["basic"] and lean & set(json.loads(r["roles"] or "[]")):
                    score[k] += 0.003
        score = {k: v for k, v in score.items() if v > 0}
    how = f.get("sort") or f.get("lean") or "relevance"
    for k in score:
        r = rows[k]
        q, cine = r["quality"] or 0.3, r["cinematic"] if r["cinematic"] is not None else 0.35
        score[k] += (
            {
                "cinematic": 0.022 * cine,
                "best": 0.012 * q + 0.01 * cine,
                "technical": 0.016 * q,
                "emotional": 0.02 * (r["emotion"] or 0),
            }.get(how, 0.003 * q + 0.002 * cine)
            + (0.003 if r["favorite"] else 0)
            - (0.006 if r["basic"] else 0)
            - (0.004 if r["usable"] == 0 and how != "cinematic" else 0)
        )
        if lean and not r["basic"]:
            score[k] += 0.008 * bool(lean & set(json.loads(r["roles"] or "[]")))
    if f.get("sort") and score:
        # Sort only among good matches, so the best-looking clip of something else never wins.
        cut = sorted(score.values(), reverse=True)[:150][-1] if words else -9
        key = dict(cinematic="cinematic", technical="quality", emotional="emotion").get(how)
        strong = {k: v for k, v in score.items() if v >= cut}
        if key:
            score = {k: (rows[k][key] if rows[k][key] is not None else -1) + v * 0.5 for k, v in strong.items()}
        elif how in ("newest", "oldest"):
            score = {k: (rows[k]["created"] or 0) * (1 if how == "newest" else -1) for k in strong}
    return score, rows, {k: v for k, v in dict(f, **({"exclude": ex} if ex else {})).items() if v is not None}, words, note


def choose(score, rows, n, diverse=False, avoid=()):
    """The first n results with repeats held back: copies, bursts, and with `diverse` also look-alikes and the same outing."""
    order = sorted(score, key=lambda k: (-score[k], -(rows[k]["created"] or 0)))
    keep, later, near, assets, copies, looks = [], [], {}, {}, set(), [image_vec.one(a) for a in avoid]
    looks = [v for v in looks if v is not None]
    for k in order:
        r = rows[k]
        same = (r["created"], r["duration"], r["width"], r["height"], k if r["duration"] and assets.get(r["asset_id"]) else 0)
        if same in copies and not assets.get(r["asset_id"]):
            continue
        b = r["event_id"] if diverse else int((r["created"] or 0) // 240)
        near[b] = near.get(b, 0) + 1
        ok = near[b] <= (1 if diverse else 2) and assets.get(r["asset_id"], 0) < (1 if diverse else 2)
        if ok and (diverse or avoid):
            v = image_vec.one(k)
            if v is not None and any(float(v @ x) > 0.8 for x in looks):
                ok = False
            elif v is not None:
                looks.append(v)
        copies.add(same)
        assets[r["asset_id"]] = assets.get(r["asset_id"], 0) + 1
        (keep if ok else later).append(k)
        if len(keep) >= n:
            break
    return (keep + later)[:n]


def search(query="", limit=12, offset=0, fields=None, **f):
    t0 = time.time()
    limit, offset = max(1, min(int(limit), 60)), max(0, int(offset))
    score, rows, got, words, note = find(query, **f)
    picked = choose(score, rows, offset + limit, yes(got.get("diverse")))[offset:]
    full = sum(1 for k in score if not rows[k]["basic"])
    show = {k: v for k, v in got.items() if k not in ("lean", "lean_role")}
    show.update(favoring=[*([got["lean"]] if got.get("lean") else []), *(got.get("lean_role") or [])] or None)
    out = dict(
        understood={k: v for k, v in show.items() if v is not None},
        matches=len(score),
        fully_read=full,
        results=[pick(dict(card(k), **({"match": why(k, words, got)} if words or got.get("sound") else {})), fields) for k in picked],
        ms=round((time.time() - t0) * 1000),
    )
    if offset + limit < len(score):
        out["next_offset"] = offset + limit
    if not picked:
        out["note"] = "Nothing matches. Try fewer filters or other words. " + (
            f"Filters used: {out['understood']}" if out["understood"] else ""
        )
    if note:
        out["note"] = note
    return out


def why(sid, words, got):
    """In a few words, what matched."""
    r = core.db().execute("SELECT * FROM words WHERE rowid=?", (sid,)).fetchone()
    out = []
    if r:
        for col, name in (("speech", "said"), ("seen", "seen"), ("feel", "feel")):
            t = r[col].lower()
            hit = [w for w in words if w[:5] in t or any(x.replace("_", " ") in t for x in ALIKE.get(w, "").split())]
            if hit:
                out.append(name + ": " + ", ".join(dict.fromkeys(hit[:4])))
    if got.get("sound"):
        n = (
            core.db()
            .execute(
                f"SELECT name,max(conf) FROM sounds WHERE asset_id=(SELECT asset_id FROM segments WHERE id=?) AND name IN ({','.join('?' * len(hear(got['sound'])))})",
                (sid, *hear(got["sound"])),
            )
            .fetchone()
        )
        if n[0]:
            out.append("heard: " + core.plain(n[0]))
    return "; ".join(out) or "similar meaning"


def pick(d, fields):
    return {k: v for k, v in d.items() if k in fields or k == "id"} if fields else d


def r1(x):
    return round(x, 1) if x is not None else None


def state(a):
    done = all(a[k + "_v"] >= v for k, v in core.VERSIONS.items())
    return "deep" if done and a["deep_v"] else "full" if done else "labels only" if not a["caption_v"] else "needs update"


def card(sid):
    """Level 1: one segment in about 300 characters. This is what an AI reads most."""
    c = core.db()
    s = c.execute("SELECT * FROM segments WHERE id=?", (sid,)).fetchone()
    if not s:
        raise KeyError(f"No clip with id {sid}")
    a = c.execute("SELECT * FROM assets WHERE id=?", (s["asset_id"],)).fetchone()
    d = dict(id=sid, asset=a["id"], kind=a["kind"], date=a["day"], place=", ".join(filter(None, [a["place"], a["country"]])) or None)
    if a["kind"] == "video":
        d.update(
            start=r1(s["start"]),
            end=r1(s["end"] if not s["basic"] else a["duration"]),
            clip_seconds=r1(a["duration"] or 0),
            motion=s["motion"],
        )
    d.update(
        description=s["description"] or "Labels only: " + ", ".join(k.replace("_", " ") for k in list(json.loads(s["labels"]))[:8]),
        action=s["action"],
        daytime=s["daytime"],
        moods=json.loads(s["moods"]),
        roles=json.loads(s["roles"] or "[]"),
        quality=s["quality"],
        cinematic=s["cinematic"],
        emotion=s["emotion"],
        confidence=s["confidence"],
    )
    said = c.execute(
        "SELECT text,english FROM transcripts WHERE asset_id=? AND status='ok' AND end>? AND start<? ORDER BY start",
        (a["id"], s["start"] or 0, s["end"] or 1e9),
    ).fetchall()
    if said:
        d["speech"] = " ".join(t["english"] or t["text"] for t in said)[:160]
    m = c.execute("SELECT * FROM moments WHERE segment_id=? ORDER BY kind='steady_shot', confidence DESC LIMIT 2", (sid,)).fetchall()
    d["best"] = [[m_["start"], m_["end"], m_["kind"]] for m_ in m]
    d["status"] = state(a)
    return {k: v for k, v in d.items() if v not in (None, [], "")}


SECTIONS = ("scenes", "moments", "speech", "sound", "technical", "related")


def details(ids, include=None):
    """Level 2: everything useful about up to 30 clips in one call. `include` picks sections."""
    inc = set(include or ("scenes", "moments", "speech", "sound", "technical"))
    bad = inc - set(SECTIONS)
    c = core.db()
    out = []
    if bad:
        raise ValueError(f"Unknown section {', '.join(sorted(bad))}. Pick from {', '.join(SECTIONS)}")
    for sid in ids[:30]:
        try:
            d = card(int(sid))
        except KeyError as e:
            out.append(dict(id=sid, error=str(e).strip("'")))
            continue
        a = c.execute("SELECT * FROM assets WHERE id=?", (d["asset"],)).fetchone()
        d.pop("best", None)
        if "scenes" in inc:
            d["scenes"] = []
            for x in c.execute("SELECT * FROM segments WHERE asset_id=? ORDER BY idx LIMIT 30", (a["id"],)):
                t = json.loads(x["detail"] or "{}")
                me = x["id"] == int(sid)
                e = dict(id=x["id"], start=r1(x["start"]), end=r1(x["end"]))
                if not me:
                    e.update(description=x["description"][:140])
                else:
                    e.update(
                        {
                            k: x[k]
                            for k in (
                                "setting",
                                "environment",
                                "weather",
                                "light",
                                "shot",
                                "activity",
                                "expression",
                                "landmark",
                                "motion",
                                "speed",
                                "shake",
                                "people",
                                "faces",
                            )
                        },
                        words_in_picture=x["text_seen"][:200],
                        tags=json.loads(x["tags"]),
                        colors=[y[0] for y in json.loads(x["colors"])],
                        fits_vertical=bool(x["crop_vertical"]) if x["crop_vertical"] is not None else None,
                        fits_horizontal=bool(x["crop_horizontal"]) if x["crop_horizontal"] is not None else None,
                        closer_look=t.get("closer"),
                    )
                d["scenes"].append({k: v for k, v in e.items() if v not in (None, "", [], "none", "none_visible", "unclear")})
        if "moments" in inc:
            d["moments"] = [moment(m, a) for m in c.execute("SELECT * FROM moments WHERE asset_id=? ORDER BY start", (a["id"],))]
        if "speech" in inc:
            d.pop("speech", None)
            t = c.execute("SELECT * FROM transcripts WHERE asset_id=? ORDER BY start LIMIT 80", (a["id"],)).fetchall()
            ok = [line(x) for x in t if x["status"] == "ok"]
            no = [line(x) for x in t if x["status"] != "ok"]
            if ok:
                d["speech"] = ok
            if no:
                d["speech_not_trusted"] = no
        if "sound" in inc:
            au = json.loads(a["audio"] or "{}")
            d["sound"] = dict(
                heard=[
                    [core.plain(n["name"]), n["start"], r1(min(n["end"], a["duration"] or n["end"])), n["conf"], n["clean"]]
                    for n in c.execute("SELECT * FROM sounds WHERE asset_id=? ORDER BY conf DESC LIMIT 8", (a["id"],))
                ],
                columns=["sound", "start", "end", "confidence", "clean"],
                loud_db=au.get("loud_db"),
                quiet_db=au.get("floor_db"),
                clipping=au.get("clipping"),
                talk_seconds=au.get("talk_seconds"),
            )
            if not d["sound"]["heard"]:
                d["sound"].pop("heard")
                d["sound"].pop("columns")
            d["sound"] = {k: v for k, v in d["sound"].items() if v is not None} or "No sound data"
        if "technical" in inc:
            d["technical"] = {
                k: a[k]
                for k in ("filename", "width", "height", "fps", "camera", "lens", "codec", "color", "lat", "lon")
                if a[k] is not None
            }
            if a["fps"] is None and a["kind"] == "video":
                d["technical"]["fps"] = "unknown until the original is fetched"
        if "related" in inc:
            d["related"] = dict(
                event=a["event_id"],
                takes=[pick(x, ("id", "description", "similarity", "relation")) for x in similar(int(sid), 4, "takes")["results"]],
            )
        if a["error"]:
            d["error"] = a["error"]
        out.append(d)
    return dict(results=out, scores_note="quality is measured. cinematic, emotion, roles and moods are AI estimates.")


def line(t):
    return {
        k: v
        for k, v in dict(
            start=t["start"],
            end=t["end"],
            text=t["text"],
            lang=t["lang"],
            english=t["english"],
            confidence=t["conf"],
            doubt=t["why"] if t["status"] != "ok" else None,
        ).items()
        if v is not None
    }


def moment(m, a):
    """Handles are the spare seconds before and after, for trims and transitions."""
    dur = a["duration"] or m["end"]
    return dict(
        clip=m["segment_id"],
        start=m["start"],
        end=m["end"],
        seconds=r1(m["end"] - m["start"]),
        kind=m["kind"],
        what=m["what"],
        why=m["why"],
        quality=m["quality"],
        cinematic=m["cinematic"],
        confidence=m["confidence"],
        plus_minus=m["margin"],
        handles=[r1(m["start"]), r1(max(0, dur - m["end"]))],
    )


def search_moments(query="", limit=12, offset=0, moment_kind=None, min_length=None, max_length=None, **f):
    """In and out points inside clips. Only fully read clips have them."""
    limit, offset = max(1, min(int(limit), 60)), max(0, int(offset))
    score, rows, got, words, note = find(query, **dict(f, complete=True, kind="video"))
    c = core.db()
    found = []
    if not score:
        return dict(
            matches=0, results=[], note=note or "No fully read clip matches. search_footage also looks at clips that only have labels."
        )
    top = sorted(score, key=lambda k: -score[k])[:900]
    kinds = set(_list(moment_kind))
    for m in c.execute(
        f"SELECT m.*,a.duration,a.day,a.place,a.country,a.id aid FROM moments m JOIN assets a ON a.id=m.asset_id WHERE m.segment_id IN ({','.join(map(str, top))})"
    ):
        n = m["end"] - m["start"]
        if (kinds and m["kind"] not in kinds) or (min_length and n < float(min_length)) or (max_length and n > float(max_length)):
            continue
        found.append((score[m["segment_id"]] + 0.006 * m["confidence"] + (0.003 if m["kind"] != "steady_shot" else 0), m))
    found.sort(key=lambda x: -x[0])
    used, out = {}, []
    for s, m in found:
        used[m["aid"]] = used.get(m["aid"], 0) + 1
        if used[m["aid"]] <= 2:
            out.append(m)
    return dict(
        matches=len(found),
        results=[dict(moment(m, m), date=m["day"], place=m["place"] or m["country"]) for m in out[offset : offset + limit]],
        **({"next_offset": offset + limit} if len(out) > offset + limit else {}),
        **({"note": note} if note else {}),
    )


def similar(sid, limit=12, mode="alike"):
    """alike: looks the same anywhere. takes: other tries of this shot, same outing. elsewhere: the same look from another day."""
    c = core.db()
    me = c.execute(
        "SELECT s.*,a.event_id,a.created,a.duration,a.width,a.height,a.day FROM segments s JOIN assets a ON a.id=s.asset_id WHERE s.id=?",
        (int(sid),),
    ).fetchone()
    limit = max(1, min(int(limit), 40))
    if not me:
        raise KeyError("No such clip")
    if mode not in ("alike", "takes", "elsewhere"):
        raise ValueError("mode is alike, takes or elsewhere")
    v = image_vec.one(int(sid))
    out, used = [], {me["asset_id"]}
    sims = image_vec.rank(v) if v is not None else {}
    if v is None or mode == "takes":  # items with labels only are compared by those labels, and only within the same outing
        mine = json.loads(me["labels"])
        n0 = sum(x * x for x in mine.values()) ** 0.5 or 1
        for r in c.execute(
            "SELECT s.id,s.labels FROM segments s JOIN assets a ON a.id=s.asset_id WHERE a.event_id=? AND (s.basic=1 OR ?)",
            (me["event_id"], v is None),
        ):
            o = json.loads(r["labels"])
            sims.setdefault(
                r["id"], 0.85 * sum(x * o.get(k, 0) for k, x in mine.items()) / (n0 * (sum(x * x for x in o.values()) ** 0.5 or 1))
            )
    order = sorted(sims, key=lambda k: -sims[k])
    info = (
        {
            r["id"]: r
            for i in range(0, min(len(order), 4000), 800)
            for r in c.execute(
                f"SELECT s.id,s.asset_id,s.basic,a.event_id,a.day,a.created,a.duration,a.width,a.height,a.missing FROM segments s JOIN assets a ON a.id=s.asset_id WHERE s.id IN ({','.join(map(str, order[i : i + 800]))})"
            )
        }
        if mode != "takes"
        else {
            r["id"]: r
            for r in c.execute(
                "SELECT s.id,s.asset_id,s.basic,a.event_id,a.day,a.created,a.duration,a.width,a.height,a.missing FROM segments s JOIN assets a ON a.id=s.asset_id WHERE a.event_id=?",
                (me["event_id"],),
            )
        }
    )
    for k in order:
        r = info.get(k)
        if (
            not r
            or r["missing"]
            or r["asset_id"] in used
            or (mode == "elsewhere" and r["day"] == me["day"])
            or (mode == "takes" and sims[k] < 0.6)
        ):
            continue
        used.add(r["asset_id"])
        exact = (r["created"], r["duration"], r["width"], r["height"]) == (me["created"], me["duration"], me["width"], me["height"])
        rel = (
            "same file or copy"
            if exact and sims[k] > 0.8
            else "labels only, not compared by picture"
            if r["basic"] or v is None
            else "nearly identical"
            if sims[k] > 0.92
            else "another take"
            if sims[k] > 0.75 and r["event_id"] == me["event_id"]
            else "similar"
        )
        out.append(dict(card(k), similarity=round(sims[k], 3), relation=rel))
        if len(out) >= limit:
            break
    ans = dict(results=out)
    if mode == "takes" and out:
        full = [x for x in [card(int(sid)), *out] if x.get("quality") is not None]
        if len(full) > 1:
            ans["strongest"] = max(full, key=lambda x: 0.5 * x["quality"] + 0.5 * x.get("cinematic", 0.3))["id"]
            ans["strongest_note"] = "Highest quality and cinematic score of these. An estimate."
    return ans


def speech(q="", limit=20, offset=0, date_from=None, date_to=None, place=None, lang=None, include_uncertain=False):
    """Lines people said, with times. Doubtful lines are left out unless asked for."""
    c = core.db()
    limit, offset = max(1, min(int(limit), 60)), max(0, int(offset))
    words = [w for w in re.findall(r"[\w'-]+", q.lower()) if w not in STOP and len(w) > 1]
    w, args = ["a.missing=0", "1" if yes(include_uncertain) else "t.status='ok'"], []
    for k, v, sql in (("f", date_from, "a.day>=?"), ("t", date_to, "a.day<=?"), ("l", lang, "t.lang=?")):
        if v:
            w.append(sql)
            args.append(v)
    if place:
        w.append("(a.place LIKE ? OR a.country LIKE ?)")
        args += [f"%{place}%"] * 2
    lines = c.execute(
        f"""SELECT t.*, a.day, a.place, a.country, (SELECT s.id FROM segments s WHERE s.asset_id=a.id AND s.start<=t.start+0.01 ORDER BY s.start DESC LIMIT 1) sid FROM transcripts t JOIN assets a ON a.id=t.asset_id WHERE {" AND ".join(w)}""",
        args,
    ).fetchall()
    sims, note = {}, None
    try:
        if q.strip() and len(said_vec.get()[0]):
            sims = said_vec.rank(embed_query(q[:500]))
    except Exception as e:
        note = "Meaning search was unavailable: " + str(e)[:100]
    top = max(sims.values(), default=0)
    out = []
    for t in lines:
        text = (t["text"] + " " + (t["english"] or "")).lower()
        n = sum(x[:5] in text for x in words)
        m = sims.get(t["sid"], 0)
        m = m if m > max(0.62, top - 0.08) else 0
        if n or m or not q.strip():
            out.append((n + m, t))
    out.sort(key=lambda x: (-x[0], -(x[1]["conf"] or 0)))
    return dict(
        matches=len(out),
        results=[
            dict(id=t["sid"], asset=t["asset_id"], **line(t), date=t["day"], place=t["place"] or t["country"])
            for _, t in out[offset : offset + limit]
        ],
        **({"next_offset": offset + limit} if len(out) > offset + limit else {}),
        **({"note": note} if note else {}),
    )


def search_sound(sound, limit=12, offset=0, clean=False, min_length=None, date_from=None, date_to=None, place=None):
    """Natural sound on its own, whatever the picture shows."""
    names = hear(sound)
    limit, offset = max(1, min(int(limit), 60)), max(0, int(offset))
    w, args = ["a.missing=0"], []
    if str(sound).lower() in ("quiet", "silence", "silent"):
        sql = (
            "SELECT a.id asset_id,'quiet' name,0 start,a.duration end,0.9 conf,0 over,1 clean,a.* FROM assets a WHERE a.sound_v>0 AND a.kind='video' AND json_extract(a.audio,'$.loud_db')<-42 AND coalesce(json_extract(a.audio,'$.talk_seconds'),0)=0 AND "
            + "a.missing=0"
        )
    else:
        w.append(f"n.name IN ({','.join('?' * len(names))})")
        args += names
        w.append("n.conf>=.4")
        w.append("n.clean>=.6" if yes(clean) else "1")
        sql = "SELECT n.*,a.day,a.place,a.country,a.audio,a.duration FROM sounds n JOIN assets a ON a.id=n.asset_id WHERE " + " AND ".join(
            w
        )
    for v, x in ((date_from, " AND a.day>=?"), (date_to, " AND a.day<=?")):
        if v:
            sql += x
            args.append(v)
    if place:
        sql += " AND (a.place LIKE ? OR a.country LIKE ?)"
        args += [f"%{place}%"] * 2
    found = {}
    for r in core.db().execute(sql, args):
        end = min(r["end"], r["duration"] or r["end"])
        n = end - r["start"]
        if min_length and n < float(min_length):
            continue
        s = r["conf"] * (0.4 + 0.6 * (r["clean"] or 0)) + min(n, 10) * 0.02
        if r["asset_id"] not in found or s > found[r["asset_id"]][0]:
            found[r["asset_id"]] = (s, r, end)
    order = sorted(found.values(), key=lambda x: -x[0])
    c = core.db()
    out = []
    for s, r, end in order[offset : offset + limit]:
        g = c.execute(
            "SELECT id,description FROM segments WHERE asset_id=? AND start<=? ORDER BY start DESC LIMIT 1",
            (r["asset_id"], r["start"] + 0.01),
        ).fetchone()
        au = json.loads(r["audio"] or "{}")
        out.append(
            {
                k: v
                for k, v in dict(
                    id=g["id"],
                    sound=core.plain(r["name"]),
                    start=r["start"],
                    end=r1(end),
                    confidence=r["conf"],
                    clean=r["clean"],
                    db_over_quiet=r["over"],
                    talk_seconds=au.get("talk_seconds"),
                    date=r["day"],
                    place=r["place"] or r["country"],
                    picture=g["description"][:90],
                ).items()
                if v is not None
            }
        )
    return dict(
        listened_for=[core.plain(n) for n in names] or [sound],
        matches=len(found),
        results=out,
        **({"next_offset": offset + limit} if len(order) > offset + limit else {}),
        **({} if out else {"note": "Nothing heard yet. Only fully read clips have sound data."}),
    )


def event_row(e):
    return {
        k: v
        for k, v in dict(
            event=e["id"],
            day=e["day"],
            about=e["about"],
            country=e["country"],
            items=e["items"],
            videos=e["videos"],
            video_minutes=r1(e["seconds"] / 60),
            hours=r1((e["end"] - e["start"]) / 3600),
        ).items()
        if v is not None
    }


def get_event(event=None, clip=None, date_from=None, date_to=None, place=None, limit=20, offset=0):
    """One outing in time order, or a list of outings."""
    c = core.db()
    limit, offset = max(1, min(int(limit), 60)), max(0, int(offset))
    if clip:
        r = c.execute("SELECT a.event_id,a.created FROM segments s JOIN assets a ON a.id=s.asset_id WHERE s.id=?", (int(clip),)).fetchone()
        if not r:
            raise KeyError("No such clip")
        event = r["event_id"]
        if not offset:
            offset = max(
                0,
                c.execute("SELECT count(*) FROM assets WHERE event_id=? AND missing=0 AND created<?", (event, r["created"])).fetchone()[0]
                - limit // 2,
            )  # start around this clip
    if not event:
        w, args = ["1"], []
        for v, x in ((date_from, "day>=?"), (date_to, "day<=?")):
            if v:
                w.append(x)
                args.append(v)
        if place:
            w.append("(place LIKE ? OR country LIKE ? OR about LIKE ?)")
            args += [f"%{place}%"] * 3
        n = c.execute(f"SELECT count(*) FROM events WHERE {' AND '.join(w)}", args).fetchone()[0]
        rows = c.execute(f"SELECT * FROM events WHERE {' AND '.join(w)} ORDER BY start LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
        return dict(matches=n, results=[event_row(e) for e in rows], **({"next_offset": offset + limit} if n > offset + limit else {}))
    e = c.execute("SELECT * FROM events WHERE id=?", (int(event),)).fetchone()
    if not e:
        raise KeyError("No such event")
    items = c.execute(
        "SELECT id,created FROM assets WHERE event_id=? AND missing=0 ORDER BY created,id LIMIT ? OFFSET ?", (e["id"], limit, offset)
    ).fetchall()
    out = []
    for a in items:
        for s in c.execute("SELECT id FROM segments WHERE asset_id=? ORDER BY idx LIMIT 1", (a["id"],)):
            out.append(
                pick(card(s["id"]), ("kind", "clip_seconds", "description", "best", "quality", "cinematic", "status"))
                | dict(minute=round((a["created"] - e["start"]) / 60))
            )
    side = lambda sql: (lambda r: dict(event=r["id"], day=r["day"], about=r["about"]) if r else None)(
        c.execute(sql, (e["start"],)).fetchone()
    )
    return dict(
        event_row(e),
        clips=out,
        previous=side("SELECT * FROM events WHERE start<? ORDER BY start DESC LIMIT 1"),
        next=side("SELECT * FROM events WHERE start>? ORDER BY start LIMIT 1"),
        **({"next_offset": offset + limit} if e["items"] > offset + limit else {}),
    )


def story(beats, per_beat=3, photos=False, **common):
    """Candidates for each part of a video in one call, without using a clip twice or repeating a look."""
    if not isinstance(beats, list) or not 0 < len(beats) <= 20:
        raise ValueError("Give 1 to 20 beats")
    per_beat = max(1, min(int(per_beat), 6))
    used, chosen, out, c = set(), [], [], core.db()
    for i, b in enumerate(beats):  # videos only, unless photos are asked for
        b = dict(b)
        q = b.pop("query", "") or ""
        want = float(b.pop("seconds", 0) or 0) or None
        role = b.get("role")
        same = b.pop("same_event_as_beat", None)
        f = {**({} if photos else {"kind": "video"}), **common, **{k: v for k, v in b.items() if k != "role"}}
        if same is not None and 0 < int(same) <= len(out) and out[int(same) - 1]["candidates"]:
            f["near"] = out[int(same) - 1]["candidates"][0]["id"]
        f.setdefault("lean_role", _list(role) or None)
        f.setdefault("lean", "best" if role != "opening_hook" else "cinematic")
        score, rows, got, words, note = find(q, **f)
        score = {k: v for k, v in score.items() if rows[k]["asset_id"] not in used and k not in used}
        ids = choose(score, rows, per_beat, True, chosen)
        cand = []
        for k in ids:
            x = card(k)
            m = [
                y
                for y in c.execute(
                    "SELECT m.*,a.duration FROM moments m JOIN assets a ON a.id=m.asset_id WHERE m.segment_id=? ORDER BY m.kind='steady_shot',m.confidence DESC",
                    (k,),
                )
            ]
            if m:
                m = moment(m[0], m[0])
                a, z = m["start"], m["end"]
                if want and z - a > want:
                    mid = (a + z) / 2
                    a, z = r1(mid - want / 2), r1(mid + want / 2)
                x["use"] = dict(
                    start=a, end=z, kind=m["kind"], confidence=m["confidence"], handles=[a, r1(max(0, x.get("clip_seconds", z) - z))]
                )
            cand.append(
                pick(
                    x,
                    (
                        "description",
                        "action",
                        "place",
                        "date",
                        "kind",
                        "clip_seconds",
                        "use",
                        "speech",
                        "quality",
                        "cinematic",
                        "emotion",
                        "status",
                    ),
                )
            )
        if ids:
            used.add(rows[ids[0]]["asset_id"])
            chosen.append(ids[0])
        fits = [k for k in ids if not role or set(_list(role)) & set(json.loads(rows[k]["roles"] or "[]"))]
        weak = "No read clip is marked for this role. These are only the closest." if ids and not fits else None
        out.append(
            dict(
                beat=i + 1,
                **({"role": role} if role else {}),
                matches=len(score),
                candidates=cand,
                **({"note": weak} if weak else {} if cand else {"note": "Nothing fits. Loosen the words or filters."}),
            )
        )
    return dict(
        beats=out,
        seconds=r1(
            sum(
                b["candidates"][0]["use"]["end"] - b["candidates"][0]["use"]["start"]
                for b in out
                if b["candidates"] and "use" in b["candidates"][0]
            )
        ),
        note="First candidate of each beat is the suggestion. seconds adds up those. Items marked labels only have no in and out points yet.",
    )


def overview():
    """What the catalog holds, in a few lines."""
    c = core.db()
    full = " AND ".join(f"a.{k}_v>={v}" for k, v in core.VERSIONS.items())
    q = lambda s: [list(r) for r in c.execute(s)]
    return dict(
        items=q(f"SELECT kind,count(*),sum({full}),sum(deep_v>0) FROM assets a WHERE missing=0 AND screenshot=0 GROUP BY kind"),
        item_columns=["kind", "found", "fully read", "deep looked"],
        reading="Items that are not fully read only have date, place and rough labels. They can still be found and are marked labels only.",
        dates=q("SELECT min(day),max(day) FROM assets WHERE missing=0 AND created>0")[0],
        events=c.execute("SELECT count(*) FROM events").fetchone()[0],
        moments=c.execute("SELECT count(*) FROM moments").fetchone()[0],
        places=q(
            "SELECT coalesce(replace(place,'near ',''),country) p,country,count(*) n FROM assets WHERE missing=0 AND country IS NOT NULL GROUP BY p,country ORDER BY n DESC LIMIT 25"
        ),
        moods=[r[0] for r in c.execute("SELECT value FROM segments, json_each(moods) GROUP BY value ORDER BY count(*) DESC LIMIT 15")],
        sounds=[
            core.plain(r[0])
            for r in c.execute("SELECT name FROM sounds WHERE conf>=.5 GROUP BY name ORDER BY count(DISTINCT asset_id) DESC LIMIT 15")
        ],
        languages=q("SELECT lang,count(DISTINCT asset_id) FROM transcripts WHERE status='ok' GROUP BY lang ORDER BY 2 DESC LIMIT 8"),
        roles=ai.ROLES,
    )
