"""The core of the placement help app: a tiny model trained in plain Python (no packages) on last year's students of your
college, so it runs on any free host. predict(x) = the answer, the chance and the why. No web code here."""
import math

import placement_data as DD

from app.my_set import SET   # Day 1 writes app/my_set.py with your set number;      # your set number: the college the model learns from
TITLE = "Placement help check"
NUMS = ["cgpa", "internships", "aptitude", "communication", "backlogs"]
FIELDS = {"branch": {"type": "choice", "choices": DD.BRANCHES}, "cgpa": {"type": "float", "min": 5.0, "max": 10.0},
          "internships": {"type": "int", "min": 0, "max": 4}, "aptitude": {"type": "int", "min": 0, "max": 100},
          "communication": {"type": "int", "min": 1, "max": 10}, "backlogs": {"type": "int", "min": 0, "max": 5}}
_M = {}            # the trained model, made once per run


def clean_rows(rows):
    """Your Level 2 cleaning in plain Python: no repeats, no missing cells, no typing mistakes."""
    seen, out = set(), []
    for r in rows:
        if r["student_id"] in seen or any(r[c] is None for c in NUMS) or not 5 <= r["cgpa"] <= 10 or r["aptitude"] > 100:
            continue
        seen.add(r["student_id"]); out.append(r)
    return out


def _vec(x, m):
    return [(x[c] - m["mean"][c]) / m["sd"][c] for c in NUMS] + [1.0 if x["branch"] == b else 0.0 for b in DD.BRANCHES]


def model():
    """Logistic regression with plain gradient descent: 300 small steps on the scaled numbers + the branch."""
    if _M:
        return _M
    rows = clean_rows(DD.students(SET)); n = len(rows)
    mean = {c: sum(r[c] for r in rows) / n for c in NUMS}
    sd = {c: (sum((r[c] - mean[c]) ** 2 for r in rows) / n) ** 0.5 or 1.0 for c in NUMS}
    _M.update(mean=mean, sd=sd, rows=n); X = [_vec(r, _M) for r in rows]; y = [r["placed"] for r in rows]
    w, b = [0.0] * len(X[0]), 0.0
    for _ in range(300):
        gw, gb = [0.0] * len(w), 0.0
        for v, t in zip(X, y):
            e = 1 / (1 + math.exp(-(b + sum(wi * vi for wi, vi in zip(w, v))))) - t
            gb += e
            for i, vi in enumerate(v):
                gw[i] += e * vi
        w = [wi - 0.5 * g / n for wi, g in zip(w, gw)]; b -= 0.5 * gb / n
    _M.update(w=w, b=b)
    return _M


def predict(x):
    """x = one student (the 6 FIELDS). Returns label, score (chance of placement, 0-100) and the 2 biggest reasons."""
    m = model(); v = _vec(x, m)
    parts = [(wi * vi, name) for wi, vi, name in zip(m["w"], v, NUMS + [f"branch {b}" for b in DD.BRANCHES]) if vi]
    chance = 1 / (1 + math.exp(-(m["b"] + sum(p for p, _ in parts))))
    why = [f"{name} {'helps' if p > 0 else 'holds back'}" for p, name in sorted(parts, key=lambda t: -abs(t[0]))[:2]]
    return {"label": "on track" if chance >= 0.5 else "help first", "score": int(round(100 * chance)), "why": why}


def sample(s, k):
    """A real input for set s: student k of this year's batch (the model never saw it)."""
    r = DD.new_batch(s)[(17 * k + 3) % 200]
    return {c: r[c] for c in FIELDS}


CASES = [   # 8 students a senior mentor checked by hand: 4 clearly on track, 4 who clearly need help first
    ({"branch": "CSE", "cgpa": 9.1, "internships": 2, "aptitude": 85, "communication": 8, "backlogs": 0}, "on track"),
    ({"branch": "ECE", "cgpa": 8.6, "internships": 3, "aptitude": 78, "communication": 7, "backlogs": 0}, "on track"),
    ({"branch": "MECH", "cgpa": 9.4, "internships": 2, "aptitude": 88, "communication": 9, "backlogs": 0}, "on track"),
    ({"branch": "IT", "cgpa": 8.4, "internships": 2, "aptitude": 80, "communication": 8, "backlogs": 0}, "on track"),
    ({"branch": "CIVIL", "cgpa": 5.8, "internships": 0, "aptitude": 35, "communication": 3, "backlogs": 3}, "help first"),
    ({"branch": "CSE", "cgpa": 6.0, "internships": 0, "aptitude": 40, "communication": 4, "backlogs": 2}, "help first"),
    ({"branch": "EEE", "cgpa": 6.2, "internships": 0, "aptitude": 45, "communication": 3, "backlogs": 4}, "help first"),
    ({"branch": "MECH", "cgpa": 5.5, "internships": 0, "aptitude": 30, "communication": 2, "backlogs": 1}, "help first"),
]
