"""Expand the editorial test edit into a deterministic output timeline and measured copy values."""
import json
import re
from pathlib import Path

from .config import ROOT

_PH = re.compile(r"\{([a-z0-9_]+)\.([a-z0-9_]+)(?::([^}]+))?\}")


def _fmt_values(events, data):
    by = {e["event_id"]: e for e in events}
    e00, e01, e02, e03, e04, e05 = (by.get(k, {}) for k in (
        "E00_pre_question_smile", "E01_short_close", "E02_long_close", "E03_complex_smile",
        "E04_self_description", "E05_contrast_laugh"))
    m01, m02, m03, m04, m05 = (x.get("measurements", {}) for x in (e01, e02, e03, e04, e05))
    return {
        "e00": {"smile_peak": e00.get("measurements", {}).get("smile_peak", 0)},
        "e01": {
            "close_frames": m01.get("close_frames", 0),
            "close_duration": m01.get("close_duration", 0),
            "after_smile_peak": m01.get("after_smile_peak") or 0,
        },
        "e02": {"pre_cut_frames": m02.get("pre_cut_frames", 0)},
        "e03": {
            "eye_to_smile_lag": m03.get("eye_to_smile_lag") or 0,
            "smile_peak": m03.get("smile_peak", 0),
            "press_peak": m03.get("press_peak", 0),
            "smile_end": m03.get("smile_end", 0),
        },
        "e04": {"brief_smile_peak": m04.get("brief_smile_peak") or 0},
        "e05": {
            "rise_time": m05.get("rise_10_90", 0),
            "smile_peak": m05.get("smile_peak", 0),
            "jaw_at_apex": m05.get("jaw_at_apex", 0),
        },
        "cmp": {
            "left_blink": round(float(data.a["blink"][1309]), 4),
            "left_smile": data.a["smile"][1309],
            "left_press": data.a["press"][1309],
            "left_jaw": data.a["jaw"][1309],
            "right_blink": data.a["blink"][2368],
            "right_smile": data.a["smile"][2368],
            "right_press": data.a["press"][2368],
            "right_jaw": data.a["jaw"][2368],
        },
    }


def render_template(text, vals):
    def sub(m):
        group, key, fmt = m.group(1), m.group(2), m.group(3) or ""
        v = vals[group][key]
        return format(v, fmt)
    return _PH.sub(sub, text)


def build_storyboard(data, events, cfg):
    sb = cfg["storyboard"]
    vals = _fmt_values(events, data)
    fps = int(cfg["analysis"]["fps"])
    blocks = []
    out_n = 0
    for src in sb["blocks"]:
        kind = src["kind"]
        b = {
            "id": src["id"], "kind": kind, "event_id": src.get("event_id"),
            "audio": src.get("audio", "original"), "section": None,
            "out_start": out_n, "copy": {},
        }
        if kind in ("live", "slow"):
            a, e, r = src["source"]
            nframes = (e - a) * r
            b.update({"source": [a, e, r], "repeat": r, "duration_s": nframes / fps,
                      "frames": [[a + off // r, off % r, out_n + off] for off in range(nframes)]})
            # keep compact map in timeline.json (output start + formula is enough for renderer)
            b["source_map"] = {"a": a, "e": e, "r": r}
            beats = []
            for bt in src.get("beats", []):
                if not (a <= bt["src"] < e):
                    raise ValueError(f"beat {bt['src']} outside block {src['id']} [{a},{e})")
                beats.append({"n": out_n + (bt["src"] - a) * r, "src": bt["src"], "theme": bt["theme"], "word": bt["word"], "tell": bt["tell"]})
            b["beats"] = beats
            out_n += nframes
        elif kind == "compare":
            nframes = int(src.get("frames", 135))
            b.update({"left": src["left"], "right": src["right"], "frames_n": nframes,
                      "duration_s": nframes / fps,
                      "beats": [{"n": out_n + bt["at"], "src": None, "theme": bt["theme"], "word": bt["word"], "tell": bt["tell"]} for bt in src.get("beats", [])]})
            out_n += nframes
        elif kind == "freeze":
            nframes = int(src.get("frames", 90))
            b.update({"still": src["still"], "frames_n": nframes, "duration_s": nframes / fps,
                      "beats": [{"n": out_n + bt["at"], "src": None, "theme": bt["theme"], "word": bt["word"], "tell": bt["tell"]} for bt in src.get("beats", [])]})
            out_n += nframes
        else:
            raise ValueError(kind)
        b["out_end"] = out_n
        c = src["copy"]
        b["copy"] = {k: (render_template(v, vals) if isinstance(v, str) else v) for k, v in c.items()}
        b["progress"] = [0.0, 1.0, 0.0] if kind == "live" else [0.0, 0.0, 1.0] if kind == "slow" else [0.0, 0.0, 0.0]
        blocks.append(b)
    timeline = {
        "title": sb["title"], "target": cfg["analysis"]["target"], "fps": fps,
        "total_frames": out_n, "duration_s": round(out_n / fps, 4),
        "blocks": blocks,
        "note": "slow = repeated source frames with instrumental bridge; compare/freeze = derived stills, not new occurrences; live = original source audio.",
        "placeholder_values": vals,
    }
    (ROOT / cfg["analysis"]["output_dir"] / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    return timeline


def attach_copy(events, timeline, cfg):
    """Add the editorial (data-filled) copy to events and interpretations; keep authorship explicit."""
    by = {e["event_id"]: e for e in events}
    for b in timeline["blocks"]:
        ev = by.get(b.get("event_id"))
        if not ev:
            continue
        c = b["copy"]
        ev["headline"] = c.get("headline", ev.get("headline", ""))
        ev["caption"] = (c.get("l1", "") + " " + c.get("l2", "")).strip()
        ev["render_block"] = b["id"]
        ev["copy_origin"] = "editorial_review; measured placeholders filled from events.json"
    out = ROOT / cfg["analysis"]["output_dir"]
    (out / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")
    interp = json.loads((out / "interpretations.json").read_text(encoding="utf-8"))
    for x in interp:
        ev = by.get(x["event_id"])
        if ev and "headline" in ev:
            x["headline"] = ev["headline"]
            x["caption"] = ev["caption"]
    (out / "interpretations.json").write_text(json.dumps(interp, ensure_ascii=False, indent=1), encoding="utf-8")
    return events
