"""Practice dataset of the AI internship, Level 2 (CareerByteCode). Works offline, needs only pandas and scikit-learn
(already in Google Colab; on a laptop: pip install -r requirements.txt).
Every set (1-20) is the placement cell of one practice college. students(s) gives last year's 800 final-year students with
the problems real data has: missing values, typing mistakes, repeated rows and one column that gives the answer away.
new_batch(s) gives this year's 200 students, which your final model has never seen. Nothing here is about a real person."""
import random

COLLEGES = ["Anna Tech", "Kaveri Engineering", "Sri Ram Institute", "Lotus College", "Nila Polytechnic", "Green Valley Tech",
            "Vision Institute", "Star Engineering", "Ganga College", "Pearl Institute", "Orbit Tech", "Sunrise College",
            "Bright Future Institute", "Royal Engineering", "Coral Tech", "Summit College", "Lakeview Institute",
            "Maple Engineering", "Horizon Tech", "Unity College"]
CITIES = ["Chennai", "Madurai", "Bengaluru", "Coimbatore", "Pune", "Hyderabad", "Kochi", "Mumbai", "Delhi", "Jaipur",
          "Lucknow", "Kolkata", "Ahmedabad", "Mysuru", "Trichy", "Chandigarh", "Indore", "Goa", "Vizag", "Puducherry"]
BRANCHES = ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"]
COLUMNS = ["student_id", "branch", "cgpa", "internships", "projects", "aptitude", "communication", "backlogs",
           "coding_hours", "certifications", "offer_letter_no", "placed"]
TARGET = "placed"
LEAK = "offer_letter_no"   # filled only for students who were placed: a model that sees it "cheats"


def shop(s):
    """The practice college of set s (the name 'shop' keeps every internship's helper the same)."""
    s = max(1, min(20, int(s))); r = random.Random(7700 + s)
    return {"set": s, "biz": COLLEGES[s - 1], "city": CITIES[s - 1], "kind": "college placement cell",
            "students": 800, "new": 200, "bar": r.choice([0.25, 0.3, 0.35])}


def _student(r, s, i, year):
    A = shop(s)
    b = r.choices(BRANCHES, weights=[30, 15, 20, 12, 13, 10])[0]
    cg = round(min(10.0, max(5.0, r.gauss(7.4, 0.9))), 2)
    it = min(4, int(abs(r.gauss(0.8, 1.0))))
    pr = min(6, int(abs(r.gauss(2.0, 1.4))))
    ap = int(min(100, max(20, r.gauss(62, 14))))
    cm = int(min(10, max(1, round(r.gauss(6, 1.8)))))
    bl = min(5, int(abs(r.gauss(0, 1.1)))) if r.random() < 0.35 else 0
    ch = int(min(30, max(0, r.gauss(8, 5))))
    ce = min(5, int(abs(r.gauss(0.9, 1.2))))
    bonus = {"CSE": 0.6, "IT": 0.5, "ECE": 0.2, "EEE": 0.0, "MECH": -0.2, "CIVIL": -0.4}[b]
    z = (1.6 * (cg - 7.4) + 0.7 * it + 0.25 * pr + 0.045 * (ap - 62) + 0.3 * (cm - 6) - 0.7 * bl + 0.07 * (ch - 8)
         + 0.15 * ce + bonus + r.gauss(0, 1.0) - 1.1 + (s % 5) * 0.12)
    placed = 1 if z > 0 else 0
    sid = f"{year % 100}{s:02d}{i:04d}"
    offer = f"OL{year}-{s:02d}{i:04d}" if placed else ""
    return {"student_id": sid, "branch": b, "cgpa": cg, "internships": it, "projects": pr, "aptitude": ap, "communication": cm,
            "backlogs": bl, "coding_hours": ch, "certifications": ce, "offer_letter_no": offer, "placed": placed}


def students(s):
    """Last year's students of set s as a list of dicts, WITH the problems of real data (missing, mistakes, repeats)."""
    s = max(1, min(20, int(s))); r = random.Random(9100 + 37 * s)
    rows = [_student(r, s, i, 2025) for i in range(1, shop(s)["students"] + 1)]
    for row in rows:                          # missing values: about 4 percent of a few columns
        for c in ("cgpa", "aptitude", "communication", "coding_hours"):
            if r.random() < 0.04:
                row[c] = None
    for k in r.sample(range(len(rows)), 6):   # typing mistakes: CGPA typed on a 100 scale, aptitude above 100
        rows[k]["cgpa"] = round(rows[k]["cgpa"] * 10, 1) if rows[k]["cgpa"] is not None else 78.0
    for k in r.sample(range(len(rows)), 4):
        rows[k]["aptitude"] = 999
    for k in r.sample(range(len(rows)), 12):  # the same student sent twice
        rows.append(dict(rows[k]))
    r.shuffle(rows)
    return rows


def new_batch(s):
    """This year's students of set s: clean, never seen by your model, with the true result for the final check."""
    s = max(1, min(20, int(s))); r = random.Random(5300 + 41 * s)
    return [_student(r, s, i, 2026) for i in range(1, shop(s)["new"] + 1)]


def save_csv(rows, path):
    """Writes rows (list of dicts) as a CSV file with the columns in COLUMNS order. Empty cell = missing."""
    import csv, os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in COLUMNS})
    return path


def ensure(s, root="."):
    """Makes data/students.csv and data/new_batch.csv of set s when they are missing. Returns both paths."""
    import os
    a, b = os.path.join(root, "data", "students.csv"), os.path.join(root, "data", "new_batch.csv")
    if not os.path.exists(a):
        save_csv(students(s), a)
    if not os.path.exists(b):
        save_csv(new_batch(s), b)
    return a, b
