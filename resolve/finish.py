"""Helper for "Fieldnotes Finish" in Resolve. All measuring happens on this Mac.

python3.12 finish.py prepare "Coast weekend" [--look natural|nostalgic|none] [--version 2] [--as "New project name"]
then in Resolve: Workspace > Scripts > Fieldnotes Finish
python3.12 finish.py result
"""

import argparse
import html
import json
import re
import sqlite3
import subprocess
import sys
from urllib.parse import unquote
from pathlib import Path

sys.path.append(str(Path.home() / "Applications/Fieldnotes AI.app/Contents/Resources/lib"))
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECTS = Path.home() / "Movies/Fieldnotes AI Projects"
ROOT = PROJECTS / ".resolve"
DB = Path.home() / "Library/Application Support/FieldnotesAI/catalog.sqlite"
STOP, GREY = 0.07329248, 0.336  # one stop of light, and middle grey, in DaVinci Intermediate
LUTS = Path("/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT")
TO_709 = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.969266, 1.8760108, 0.041556], [0.0556434, -0.2040259, 1.0572252]]) @ np.array(
    [[0.70062239, 0.14877482, 0.10105872], [0.27411851, 0.8736319, -0.14775041], [-0.09896291, -0.13789533, 1.32591599]]
)  # DaVinci Wide Gamut to ordinary screen colours
COLOURS = dict(
    Section="Blue",
    Build="Yellow",
    Climax="Red",
    Drop="Red",
    Pause="Cyan",
    Reveal="Green",
    Sound="Purple",
    Check="Pink",
    Transition="Lavender",
)
# Small numbers on purpose: contrast, colour, warmth, lifted shadows.
LOOKS = dict(
    natural=dict(contrast=1.06, sat=1.08, warm=0.0015, lift=0),
    nostalgic=dict(contrast=0.95, sat=0.93, warm=0.006, lift=0.012),
    rich=dict(contrast=1.0, sat=1.14, warm=0.005, lift=0.006, vibrance=0.22),
)


# ---- before Resolve ----
def prepare(a):
    home = PROJECTS / a.project
    plans = sorted(home.glob("Timeline v* plan.json"), key=lambda f: int(re.search(r"v(\d+) plan", f.name)[1]))
    if a.version:
        plans = [f for f in plans if f.name == f"Timeline v{a.version} plan.json"]
    if not plans:
        raise SystemExit("No exported timeline there. Export it from Fieldnotes first.")
    d = json.loads(plans[-1].read_text())
    v = d["version"]
    fps = d["export"]["fps"]
    w, h = dict([("9:16", (1080, 1920)), ("16:9", (1920, 1080)), ("1:1", (1080, 1080))]).get(d["shape"], (1080, 1920))
    facts = {}
    if DB.exists():
        c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        for s in d["shots"]:
            r = c.execute("SELECT daytime,light,environment,setting,people FROM segments WHERE id=?", (s["id"],)).fetchone()
            facts[s["n"]] = dict(r) if r else {}
    lines = [
        ("project", a.name or f"{d['project']} finished"),
        ("timeline", f"{d['project']} v{v}"),
        ("xml", home / f"Timeline v{v}.xml"),
        ("width", w),
        ("height", h),
        ("fps", f"{fps:.3f}".rstrip("0").rstrip(".")),
        ("look", a.look),
        ("nodes", HERE / "nodes.drx"),
        ("tool", Path(__file__).resolve()),
    ]
    if getattr(a, "into", None):  # a new timeline next to the older ones, in the project that is open in Resolve
        lines[0] = ("project", a.into)
        lines[1] = ("timeline", a.name or f"{d['project']} v{v}")
        lines.append(("into", a.into))
        for f in dict.fromkeys(re.findall(r"<pathurl>file://(?:localhost)?(.*?)</pathurl>", (home / f"Timeline v{v}.xml").read_text())):
            lines.append(("media", unquote(html.unescape(f))))
    for s in d["shots"]:
        f = facts.get(s["n"], {})
        lines.append(("shot", s["n"], *[f.get(k) or "" for k in ("daytime", "light", "environment", "setting", "people")]))
    for s in d["shots"]:
        if s.get("speed", 1) < 1:
            lines.append(("slow", s["n"]))
    for s in d["shots"]:
        if s.get("colour"):
            lines.append(("colour", s["n"], s["colour"].get("sat", 1), s["colour"].get("warm", 0), s["colour"].get("sky", 0)))
    for s in d["shots"]:
        if (s.get("colour") or {}).get("sky"):
            lines.append(("sky", s["n"], sky_table(s["colour"]["sky"])))
    if d.get("title"):
        q = d["title"]
        lines.append(("title", q["text"], round(q["until"] * fps), q.get("height", 0.5)))
        for f in q.get("fonts", []):
            lines.append(("font", round(f["at"] * fps), f["font"], f["style"], f.get("size", 0.3)))  # the letters change on these beats
    if getattr(a, "video", False):
        lines.append(("video", home / f"{a.name or d['project']}.mp4"))
    for m in d.get("markers", []):
        lines.append(("marker", round(m["at"] * fps), COLOURS.get(m["kind"], "Blue"), m["name"], m["note"]))
    write(lines)
    print(f"Ready: {len(d['shots'])} shots, {len(d.get('markers', []))} markers. In Resolve press Workspace > Scripts > Fieldnotes Finish.")


def write(lines):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "result.txt").unlink(missing_ok=True)
    (ROOT / "state.json").unlink(missing_ok=True)
    (ROOT / "job.txt").write_text("\n".join("\t".join(re.sub(r"[\t\r\n]+", " ", str(x)) for x in l) for l in lines) + "\n")


# ---- called by the script inside Resolve ----
def read(f):
    r = subprocess.run(
        [
            next(p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(p).exists()),
            "-v",
            "error",
            "-i",
            str(f),
            "-vf",
            "scale=96:96:flags=area",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(r.stdout, "u1").reshape(-1, 3) / 255


def look_at(files):
    x = np.concatenate([read(f) for f in files])
    lin = np.clip(x, 0, 1) ** 2.4
    y = lin @ [0.2126, 0.7152, 0.0722]
    hi, lo = x.max(1), x.min(1)
    sat = (hi - lo) / np.maximum(hi, 0.02)
    ev = float(np.mean(np.log2(np.clip(y, 0.002, 0.9) / 0.18)))  # how bright it feels, in stops from middle grey
    grey = (sat < 0.18) & (hi > 0.15) & (hi < 0.72)  # surfaces that are probably neutral, without hazy sky
    cast = np.log2(np.maximum(lin[grey], 1e-4)).mean(0) if grey.sum() > 0.04 * len(x) else None
    return dict(
        ev=ev,
        cast=(cast - cast.mean()).tolist() if cast is not None else None,
        white=float((lo > 0.985).mean()),
        top=float(np.quantile(hi, 0.99)),
        black=float((hi < 0.012).mean()),
        sat=float(sat[hi > 0.1].mean()) if (hi > 0.1).any() else 0,
        green=float(((x[:, 1] > x[:, 0]) & (x[:, 1] > x[:, 2]) & (sat > 0.25)).mean()),
    )


def decide(m, facts, group):
    """Stops of light and a colour shift for one shot. Night stays night, sunsets stay warm, and nothing moves far."""
    day, light, *_ = facts
    night = day == "night"
    mood = night or day == "sunrise_or_sunset" or light in ("golden", "blue_hour", "artificial", "neon")
    lo, hi = (-5, -1.6) if night else (-2.2, 0) if mood else (-1.0, 0.5)
    goal = min(hi, max(lo, m["ev"]))
    ev = goal - m["ev"]
    if not mood:
        ev += 0.25 * (group - (m["ev"] + ev))  # daytime shots lean a little toward each other
    ev = float(np.clip(ev * 0.8, -0.5, 0.2 if mood else 0.5))
    if ev > 0 and m["top"] > 0.93:
        ev *= 0.5  # bright skies are kept
    wb = np.zeros(3)
    if m["cast"] and not mood:
        wb = np.clip(-0.35 * np.array(m["cast"]), -0.1, 0.1)
    return ev, wb


def base(space, hdr):
    """The fixed part for a kind of clip: stops of light and contrast that bring Resolve's conversion back to how the clip was meant to look."""
    if "HLG" in space or "2084" in space or "PQ" in space:
        return -0.6, 1.15
    return (0, 1.25) if hdr else (0, 1)


def cdl(shot, node, slope, offset, sat):
    return "\t".join(
        ["cdl", str(shot), str(node), " ".join(f"{x:.5f}" for x in slope), " ".join(f"{x:.5f}" for x in offset), "1 1 1", f"{sat:.4f}"]
    )


def richness(look, m, people, own=(1, 0)):
    """How much colour one shot gets. Vibrance: pale shots get more, strong ones and people less. `own` is what was asked for just this shot."""
    strong = m["sat"] > 0.5 or m["green"] > 0.45
    s = look["sat"]
    if s > 1:
        s = 1 + (s - 1 + look.get("vibrance", 0) * max(0, 0.35 - m["sat"]) / 0.35) * (0.35 if strong else 0.7 if people else 1)
    return min(1.7, s * own[0])


def sky_blue(rgb, strength):
    """Deepens only sky blue. Takes and gives DaVinci Intermediate colours. White clouds, pinks, greens, skin and dark parts stay as they are."""
    lin = np.where(rgb <= 0.02740668, rgb / 10.44426855, 2 ** (rgb / 0.07329248 - 7) - 0.0075)
    v = np.cbrt(lin @ TO_709.T)
    hi, lo = v.max(-1), v.min(-1)
    d = np.maximum(hi - lo, 1e-9)
    r, g, b = v[..., 0], v[..., 1], v[..., 2]
    hue = np.where(hi == b, 240 + 60 * (r - g) / d, np.where(hi == g, 120 + 60 * (b - r) / d, 60 * (g - b) / d))
    ramp = lambda x, a, z: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (z - a), 0, 1))
    m = strength * ramp(hue, 188, 205) * (1 - ramp(hue, 232, 248)) * ramp((hi - lo) / np.maximum(hi, 1e-6), 0.02, 0.09) * ramp(hi, 0.4, 0.6)
    mid = v @ [0.2126, 0.7152, 0.0722]
    new = (mid[..., None] + (v - mid[..., None]) * (1 + 1.6 * m)[..., None]) * (1 - 0.12 * m)[..., None]
    lin = np.where(m[..., None] > 0, new**3 @ np.linalg.inv(TO_709).T, lin)
    return np.where(
        m[..., None] > 0, np.where(lin <= 0.00262409, lin * 10.44426855, (np.log2(np.maximum(lin, 0.0026) + 0.0075) + 7) * 0.07329248), rgb
    )


def sky_table(strength, folder=None):
    """Writes the change as a small colour table that Resolve can put on a shot. Returns its name."""
    folder = folder or LUTS
    n = 33
    g = np.linspace(0, 1, n)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")
    x = sky_blue(np.stack([r, gr, b], -1).reshape(-1, 3), strength)
    name = f"Fieldnotes/Sky {round(strength * 100):03}.cube"
    f = Path(folder) / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f'TITLE "Fieldnotes sky {strength:g}"\nLUT_3D_SIZE {n}\n' + "".join("{:.6f} {:.6f} {:.6f}\n".format(*tuple(q)) for q in x))
    return name


def measure(n):
    job = [l.split("\t") for l in (ROOT / "job.done.txt").read_text().splitlines()]
    facts = {int(l[1]): l[2:] for l in job if l[0] == "shot"}
    look = LOOKS[next(l[1] for l in job if l[0] == "look")]
    f = ROOT / "state.json"
    st = json.loads(f.read_text()) if f.exists() else {}
    own = {int(l[1]): tuple(float(x) for x in l[2:]) for l in job if l[0] == "colour"}
    spaces = (ROOT / "spaces.txt").read_text().splitlines()
    hdr = any("HLG" in x or "2084" in x or "PQ" in x for x in spaces)
    fixed = {i: base(spaces[i - 1], hdr) for i in facts}

    def balance(i, ev=0, wb=(0, 0, 0)):
        e, c = fixed[i]
        print(cdl(i, 1, (c, c, c), [GREY * (1 - c) + STOP * (e + ev + w) for w in wb], 1))

    if n == 0:
        for i in facts:
            balance(i)
        print("end")
        return
    now = {i: look_at(sorted((ROOT / "frames").glob(f"{n}_{i:02}_*.jpg"))) for i in facts}
    day = [m["ev"] for i, m in now.items() if facts[i][0] not in ("night", "sunrise_or_sunset")]
    group = float(np.median(day)) if day else -1
    for i, m in now.items():
        s = st.setdefault(str(i), dict(ev=0, wb=[0, 0, 0], seen=[]))
        s["seen"].append(m)
        if n < 3:
            ev, wb = decide(m, facts[i], group)
            k = 1 if n == 1 else 0.6
            s["ev"] = float(np.clip(s["ev"] + ev * k, -0.6, 0.6))
            s["wb"] = np.clip(np.array(s["wb"]) + wb * k, -0.12, 0.12).tolist()
            balance(i, s["ev"], s["wb"])
        if n == 2:  # the look goes on last, softer where colours are already strong
            full = m["black"] > 0.06 or m["white"] > 0.004
            c = 1 + (look["contrast"] - 1) * (0.3 if full and look["contrast"] > 1 else 1)
            sat = richness(look, m, facts[i][4] not in ("", "0"), own.get(i, (1, 0)))
            warm = look["warm"] * (2 if facts[i][0] == "sunrise_or_sunset" else 1) + own.get(i, (1, 0))[1]
            o = GREY * (1 - c) + look["lift"]
            print(cdl(i, 2, (c, c, c), (o + warm, o, o - warm), sat))
        if n == 3:
            a, b = s["seen"][0], m
            print(
                "\t".join(
                    [
                        "note",
                        str(i),
                        f"light {s['ev']:+.2f} stops",
                        f"brightness {a['ev']:.2f} to {b['ev']:.2f}",
                        f"clipped white {a['white']:.1%} to {b['white']:.1%}",
                        f"crushed black {a['black']:.1%} to {b['black']:.1%}",
                        f"colour {a['sat']:.2f} to {b['sat']:.2f}",
                    ]
                )
            )
    f.write_text(json.dumps(st))
    print("end")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest="do", required=True)
    x = q.add_parser("prepare")
    x.add_argument("project")
    x.add_argument("--look", choices=[*LOOKS, "none"], default="natural")
    x.add_argument("--version", type=int)
    x.add_argument("--as", dest="name")
    x.add_argument("--video", action="store_true", help="also save a finished video file next to the timeline")
    x.add_argument("--into", help="add the timeline to this project, which must be open in Resolve, and call it what --as says")
    x = q.add_parser("measure")
    x.add_argument("round", type=int)
    q.add_parser("result")
    a = p.parse_args()
    if a.do == "prepare":
        prepare(a)
    elif a.do == "measure":
        measure(a.round)
    else:
        print((ROOT / "result.txt").read_text() if (ROOT / "result.txt").exists() else "Not finished yet")
