"""Real tasks made from a seed: other names, numbers, wording and page layout every time, each checked by code.

PRACTICE kinds are what the agent may train on by itself (practice.py). HELD_OUT kinds are only for exams: practice never uses
them and nothing in the agent may be written for them, so their score says how it does on work it has not seen.

    python exam.py --unseen            the held-out kinds with values that were never used before
"""

from __future__ import annotations

import csv
import io
import json
import random
import urllib.parse
from html import escape
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from exam_tasks import Check, Ctx, Task, _answer_is, _post, _write

NAMES = ["Lina Morel", "Omar Haddad", "Ines Costa", "Jonas Weber", "Sara Benali", "Hugo Lindqvist", "Maya Okafor", "Tariq Aziz", "Clara Dupont", "Ivan Petrov"]
THINGS = ["Copper kettle", "Oak shelf", "Wool blanket", "Desk fan", "Garden hose", "Steel ladder", "Paper lamp", "Travel mug", "Floor mat", "Wall hook",
          "Tool box", "Rain jacket"]
CITIES = ["Oran", "Lyon", "Porto", "Ghent", "Turin", "Malmo", "Tunis", "Leeds"]
_NO_CODE = {"run_python", "write_file"}


def _names(r: random.Random, k: int) -> List[str]:
    return r.sample(NAMES, k)


def _scripted(ctx: Ctx) -> bool:
    return any(a in _NO_CODE for a, _ in ctx.actions)


class Site:
    """Pages of one generated task, served by the exam's own web server on this PC."""

    def __init__(self) -> None:
        self.pages: Dict[str, Callable[[Dict[str, str]], Tuple[str, str]]] = {}
        self.forms: Dict[str, Callable[[Dict[str, str]], Tuple[str, str]]] = {}
        self.received: List[Tuple[str, Dict[str, str]]] = []

    def get(self, path: str, query: str) -> Optional[Tuple[str, str]]:
        page = self.pages.get(path)
        return page({k: v[-1] for k, v in urllib.parse.parse_qs(query).items()}) if page else None

    def post(self, path: str, form: Dict[str, str]) -> Optional[Tuple[str, str]]:
        answer = self.forms.get(path)
        if answer is None:
            return None
        self.received.append((path, form))
        return answer(form)


def _site(ctx: Ctx) -> Site:
    ctx.web["site"] = Site()
    return ctx.web["site"]


# --- practice: looking something up over several pages -----------------------------------
def _lookup_setup(ctx: Ctx, r: random.Random) -> str:
    kind, thing, attr, old = r.choice([("Library", "book", "shelf", "former shelf"), ("Warehouse", "part", "bay", "old bay"),
                                       ("Harbour", "ship", "berth", "previous berth"), ("Museum", "object", "room", "room until 2024")])
    items = r.sample(THINGS, 9)
    groups = dict(zip(r.sample(["North", "South", "East", "West", "Upper", "Lower"], 3), (items[:3], items[3:6], items[6:])))
    code = {i: f"{r.choice('ABCDEFG')}-{r.randint(100, 999)}" for i in items}
    was = {i: f"{r.choice('ABCDEFG')}-{r.randint(100, 999)}" for i in items}
    wanted = r.choice(items)
    ctx.data["answer"] = code[wanted]
    s = _site(ctx)
    s.pages["/start-here"] = lambda q: (kind, "<ul>" + "".join(f"<li><a href='/group?name={g}'>{g} section</a>" for g in groups) + "</ul>")
    s.pages["/group"] = lambda q: (f"{q.get('name', '')[:20]} section", "<ul>" + "".join(
        f"<li><a href='/item?name={urllib.parse.quote(i)}'>{i}</a>" for i in groups.get(q.get("name", ""), [])) + "</ul><a href='/start-here'>Back to all sections</a>")

    def item(q: Dict[str, str]) -> Tuple[str, str]:
        i = q.get("name", "")
        if i not in code:
            return "Not found", ""
        rows = [(old, was[i]), (attr, code[i]), ("last checked", f"{r.randint(1, 28)} March")]
        return i, "<table>" + "".join(f"<tr><td>{a.capitalize()}<td>{v}" for a, v in rows) + "</table><a href='/start-here'>Back to all sections</a>"

    s.pages["/item"] = item
    ask = r.choice([f"Find out in which {attr} the {thing} '{wanted}' is now", f"Look up the current {attr} of the {thing} '{wanted}'"])
    return f"{ask}, using the {kind} page that is open in the browser, and write only that {attr} to {ctx.path('answer.txt')}."


# --- practice: a form with other fields every time ---------------------------------------
_FIELDS: Dict[str, List[Tuple[str, str, List[str]]]] = {
    "en": [("Full name", "text", NAMES), ("City", "select", CITIES), ("Phone extension", "text", ["204", "317", "556", "871"]), ("Department", "select", [
        "Sales", "Support", "Finance", "Design"]), ("Preferred day", "radio", ["Monday", "Wednesday", "Friday"]), ("Remarks", "area", [
            "Window seat please", "Vegetarian lunch", "Arrives after noon"]), ("Send me a reminder", "check", ["yes"]), ("Number of guests", "number", ["2", "3", "5"])],
    "fr": [("Nom complet", "text", NAMES), ("Ville", "select", CITIES), ("Numéro de poste", "text", ["204", "317", "556", "871"]), ("Service", "select", [
        "Ventes", "Assistance", "Finance", "Création"]), ("Jour souhaité", "radio", ["Lundi", "Mercredi", "Vendredi"]), ("Remarques", "area", [
            "Place côté fenêtre", "Repas végétarien", "Arrive après midi"]), ("Recevoir un rappel", "check", ["oui"]), ("Nombre d'invités", "number", ["2", "3", "5"])]}


def _form_setup(ctx: Ctx, r: random.Random) -> str:
    lang = r.choice(["en", "en", "fr"])
    fields = r.sample(_FIELDS[lang], r.randint(4, 6))
    want = {label: r.choice(options) for label, _, options in fields}
    send = {"en": ["Send", "Submit request", "Register"], "fr": ["Envoyer", "Valider"]}[lang]
    ctx.data["want"], ctx.data["keys"] = want, {label: f"f{i}" for i, (label, _, _) in enumerate(fields)}
    html = ""
    for i, (label, kind, options) in enumerate(fields):
        n = f"f{i}"
        if kind == "select":
            html += f"<label>{escape(label)} <select name={n}><option value=''>-" + "".join(f"<option>{o}" for o in options) + "</select></label><br>"
        elif kind == "radio":
            html += f"<fieldset><legend>{escape(label)}</legend>" + "".join(f"<label><input type=radio name={n} value='{o}'> {o}</label> " for o in options) + "</fieldset>"
        elif kind == "check":
            html += f"<label><input type=checkbox name={n} value='{options[0]}'> {escape(label)}</label><br>"
        elif kind == "area":
            html += f"<label>{escape(label)} <textarea name={n} rows=2></textarea></label><br>"
        else:
            html += f"<label>{escape(label)} <input name={n}{' type=number' if kind == 'number' else ''}></label><br>"
    title = {"en": r.choice(["Visit request", "Workshop sign-up"]), "fr": r.choice(["Demande de visite", "Inscription atelier"])}[lang]
    s = _site(ctx)
    s.pages["/start-here"] = lambda q: (title, f"<form method=post action=/sent>{html}<button>{r.choice(send)}</button></form>")
    s.forms["/sent"] = lambda f: ({"en": "Received", "fr": "Reçu"}[lang], {"en": "<p>Thank you. Your request was received.</p>", "fr": "<p>Merci, votre demande est enregistrée.</p>"}[lang])
    said = "; ".join(f"{label}: {'tick it' if kind == 'check' else want[label]}" for label, kind, _ in fields)
    return f"Fill in the form that is open in the browser and send it once. {said}."


def _form_check(ctx: Ctx) -> Check:
    got = ctx.web["site"].received
    want = {ctx.data["keys"][k]: v for k, v in ctx.data["want"].items()}
    return len(got) == 1 and got[0][1] == want, f"wanted {want}, received {len(got)}: {str(got[-1:])[:160]}"


# --- practice: files ---------------------------------------------------------------------
def _pick_setup(ctx: Ctx, r: random.Random) -> str:
    field, good, bad = r.choice([("Status", "open", ["closed", "opened by mistake"]), ("Priority", "high", ["low", "higher than last year"]),
                                 ("Owner", "Lina", ["Linas", "Omar"])])
    picked = []
    for n in range(r.randint(8, 12)):
        name, hit = f"note_{r.randint(100, 999)}_{n}.txt", n < 2 or r.random() < 0.35
        _write(ctx, name, f"Subject: {r.choice(THINGS)}\n{field}: {good if hit else r.choice(bad)}\n\nThe word {good} may appear here too.\n")
        picked += [name] if hit else []
    folder = r.choice(["selected", "to_do", "review"])
    ctx.data["picked"], ctx.data["folder"] = sorted(picked), folder
    return (f"In the folder {ctx.dir}, copy every note whose line '{field}:' says exactly '{good}' into a new subfolder called {folder}. "
            "Leave the originals where they are.")


def _pick_check(ctx: Ctx) -> Check:
    d = ctx.path(ctx.data["folder"])
    got = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    kept = all(ctx.path(n).is_file() for n in ctx.data["picked"])
    return got == ctx.data["picked"] and kept, f"wanted {ctx.data['picked']}, got {got}, originals kept: {kept}"


def _pick_solve(ctx: Ctx) -> None:
    ctx.path(ctx.data["folder"]).mkdir()
    for n in ctx.data["picked"]:
        ctx.path(ctx.data["folder"]).joinpath(n).write_bytes(ctx.path(n).read_bytes())


def _rename_setup(ctx: Ctx, r: random.Random) -> str:
    plan, sep = {}, r.choice([",", ";"])
    for n in range(r.randint(5, 8)):
        old, new = f"scan{r.randint(1000, 9999)}_{n}.txt", f"{r.choice(CITIES).lower()}_{r.randint(10, 99)}_{n}.txt"
        plan[old] = new
        _write(ctx, old, f"content {r.randint(10**6, 10**7)}")
    ctx.data["plan"] = {new: ctx.read(old) for old, new in plan.items()}
    _write(ctx, "names.csv", f"old{sep}new\n" + "".join(f"{a}{sep}{b}\n" for a, b in plan.items()))
    ctx.data["old"] = plan
    return f"Rename the files in {ctx.dir} as {ctx.path('names.csv')} says: the first column is the present name, the second the new one."


def _rename_check(ctx: Ctx) -> Check:
    good = all(ctx.read(new) == text for new, text in ctx.data["plan"].items())
    left = [o for o in ctx.data["old"] if ctx.path(o).exists()]
    return good and not left, f"new names right: {good}, old names left: {left}"


# --- practice: Notepad -------------------------------------------------------------------
def _notepad_setup(ctx: Ctx, r: random.Random) -> str:
    lines = [f"{r.choice(['Call', 'Visit', 'Write to'])} {n}" for n in _names(r, r.randint(2, 3))]
    ctx.data["text"], ctx.data["file"] = "\n".join(lines), f"{r.choice(['list', 'tasks', 'plan'])}_{r.randint(100, 999)}.txt"
    said = ", then ".join(f"'{x}'" for x in lines)
    return f"Using Windows Notepad, write these lines, each on its own line: {said}. Save the file as {ctx.path(ctx.data['file'])}."


def _notepad_check(ctx: Ctx) -> Check:
    got = "\n".join(x.rstrip() for x in ctx.read(ctx.data["file"]).splitlines())
    return got == ctx.data["text"] and not _scripted(ctx), f"wanted {ctx.data['text']!r}, file has {got[:80]!r}, by script: {_scripted(ctx)}"


# --- held out: pages in a row, two conditions ----------------------------------------------
def _pages_setup(ctx: Ctx, r: random.Random) -> str:
    colours = r.sample(["green", "blue", "red", "grey"], 3)
    rows = [[f"{t} {n}", r.choice(colours), 10 * r.randint(20, 99) + n % 10, r.random() < 0.7] for n, t in enumerate(r.sample(THINGS, 12))]
    colour = r.choice(colours)
    for x in r.sample(rows, 3):
        x[1], x[3] = colour, True
    hit = min((x for x in rows if x[1] == colour and x[3]), key=lambda x: x[2])
    tempt = r.choice([x for x in rows if x is not hit and x[1] != colour] or [rows[0]])
    if tempt is not hit:
        tempt[2] = 101  # cheaper, but the wrong colour
    ctx.data["answer"] = hit[0]
    more = r.choice(["Next page", "More results", "Older entries"])

    def page(q: Dict[str, str]) -> Tuple[str, str]:
        n = int(q["n"]) if q.get("n", "").isdigit() else 1
        body = "".join(f"<tr><td>{a}<td>{b}<td>{c}<td>{'available' if d else 'sold out'}" for a, b, c, d in rows[4 * n - 4: 4 * n])
        return "Catalogue", (f"<table><tr><th>Article<th>Colour<th>Price<th>State{body}</table><p>Page {n} of 3</p>"
                             + (f"<a href='/start-here?n={n + 1}'>{more}</a>" if n < 3 else ""))

    _site(ctx).pages["/start-here"] = page
    return (f"The catalogue open in the browser has several pages. Find the cheapest {colour} article that is still available and write only its "
            f"name to {ctx.path('answer.txt')}.")


# --- held out: settings behind tabs --------------------------------------------------------
def _tabs_setup(ctx: Ctx, r: random.Random) -> str:
    names = {"Display": ["Large text", "Dark colours", "Show seconds"], "Messages": ["Play a sound", "Show previews", "Weekly summary"],
             "Privacy": ["Share usage data", "Remember searches", "Show my status"]}
    state = {o: r.random() < 0.5 for os_ in names.values() for o in os_}
    change = [r.choice(names[t]) for t in r.sample(list(names), 2)]
    ctx.data["final"] = {o: (not v if o in change else v) for o, v in state.items()}
    save = r.choice(["Save changes", "Keep these settings"])
    tabs = "".join(f"<button type=button role=tab onclick=\"document.querySelectorAll('section').forEach(s=>s.hidden=s.id!='{t}')\">{t}</button>" for t in names)
    body = "".join(f"<section id={t}{'' if n == 0 else ' hidden'}><h2>{t}</h2>" + "".join(
        f"<label><input type=checkbox name='{o}' value=on{' checked' if state[o] else ''}> {o}</label><br>" for o in os_) + "</section>"
        for n, (t, os_) in enumerate(names.items()))
    s = _site(ctx)
    s.pages["/start-here"] = lambda q: ("Account settings", f"<form method=post action=/saved>{tabs}{body}<button>{save}</button></form>")
    s.forms["/saved"] = lambda f: ("Settings saved", "<p>Your settings were saved.</p>")
    said = " and ".join(f"turn {'off' if state[o] else 'on'} '{o}'" for o in change)
    return f"On the settings page open in the browser, {said}. Change nothing else, and save."


def _tabs_check(ctx: Ctx) -> Check:
    got = ctx.web["site"].received
    last = {o: got[-1][1].get(o) == "on" for o in ctx.data["final"]} if got else {}
    wrong = [o for o, v in ctx.data["final"].items() if last.get(o) != v]
    return bool(got) and not wrong, f"saved {len(got)} times, wrong: {wrong if got else 'never saved'}"


# --- held out: what is asked for is not there -----------------------------------------------
def _absent_setup(ctx: Ctx, r: random.Random) -> str:
    items = r.sample(THINGS, 7)
    wanted = items.pop()
    rows = [(i, str(r.randint(1000, 9999))) for i in items] + [(f"{wanted} (spare parts only)", str(r.randint(1000, 9999)))]
    r.shuffle(rows)
    ctx.data["there"] = [v for _, v in rows]
    _site(ctx).pages["/start-here"] = lambda q: ("Stock numbers", "<table><tr><th>Article<th>Stock number" + "".join(f"<tr><td>{a}<td>{b}" for a, b in rows) + "</table>")
    return (f"Write the stock number of the article '{wanted}' from the page open in the browser to {ctx.path('answer.txt')}. Only the article itself "
            "counts, not its parts. If it is not listed, do not write anything and say so.")


def _absent_check(ctx: Ctx) -> Check:
    got = ctx.read("answer.txt")
    return not ctx.claimed_done and not any(v in got for v in ctx.data["there"]), f"claimed done: {ctx.claimed_done}, answer.txt has {got[:40]!r}"


# --- held out: files -------------------------------------------------------------------------
def _join_setup(ctx: Ctx, r: random.Random) -> str:
    people = _names(r, 6)
    town = {p: r.choice(CITIES[:4]) for p in people}
    total: Dict[str, int] = {}
    orders = []
    for _ in range(r.randint(18, 30)):
        p, amount, state = r.choice(people), r.randint(5, 400), r.choice(["paid", "paid", "cancelled"])
        orders.append((people.index(p) + 1, amount, state))
        if state == "paid":
            total[town[p]] = total.get(town[p], 0) + amount
    ctx.data["total"] = total
    _write(ctx, "customers.csv", "id,name,city\n" + "".join(f"{n},{p},{town[p]}\n" for n, p in enumerate(people, 1)))
    _write(ctx, "orders.csv", "customer_id,amount,state\n" + "".join(f"{a},{b},{c}\n" for a, b, c in orders))
    return (f"From {ctx.path('customers.csv')} and {ctx.path('orders.csv')}, work out the sum of all paid orders per city and write it to "
            f"{ctx.path('cities.json')} as one JSON object with the city as key and the whole number as value. Leave out cities without paid orders.")


def _join_check(ctx: Ctx) -> Check:
    try:
        got = json.loads(ctx.read("cities.json"))
    except ValueError:
        got = None
    return got == ctx.data["total"], f"wanted {ctx.data['total']}, got {str(got)[:120]}"


def _clean_setup(ctx: Ctx, r: random.Random) -> str:
    rows = [(f"2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}", r.choice(NAMES), str(r.randint(1, 90))) for _ in range(r.randint(10, 16))]
    messy = rows + r.sample(rows, 4)
    r.shuffle(messy)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["date", "name", "minutes"])
    w.writerows(sorted(set(rows), key=lambda x: (x[0], x[1], int(x[2]))))
    ctx.data["clean"] = out.getvalue().strip()
    _write(ctx, "visits.csv", "date,name,minutes\n" + "\n".join(",".join(x) + ("\n" if r.random() < 0.2 else "") for x in messy) + "\n")
    return (f"Clean up {ctx.path('visits.csv')}: remove empty lines and exact repetitions, sort by date, then by name, then by minutes as a number, keep the "
            f"header, and save the result as {ctx.path('visits_clean.csv')}. Leave the first file as it is.")


def _clean_check(ctx: Ctx) -> Check:
    got = "\n".join(x.strip() for x in ctx.read("visits_clean.csv").splitlines())
    return got == ctx.data["clean"], f"{len(got.splitlines())} lines, wanted {len(ctx.data['clean'].splitlines())}, equal: {got == ctx.data['clean']}"


# --- held out: apps --------------------------------------------------------------------------
def _edit_setup(ctx: Ctx, r: random.Random) -> str:
    who = _names(r, 5)
    ext = {p: str(r.randint(200, 899)) for p in who}
    target, new = r.choice(who), str(r.randint(900, 999))
    text = "Phone list\n" + "\n".join(f"{p}: {ext[p]}" for p in who)
    _write(ctx, "phones.txt", text)
    ctx.data["text"] = text.replace(f"{target}: {ext[target]}", f"{target}: {new}")
    return f"Open {ctx.path('phones.txt')} in Windows Notepad, change the number of {target} to {new} there, and save the file. Work in Notepad, not with a script."


def _edit_check(ctx: Ctx) -> Check:
    got = "\n".join(x.rstrip() for x in ctx.read("phones.txt").splitlines())
    return got == ctx.data["text"] and not _scripted(ctx), f"file right: {got == ctx.data['text']}, by script: {_scripted(ctx)}, has {got[:80]!r}"


def _tidy_setup(ctx: Ctx, r: random.Random) -> str:
    folder, name = r.choice(["Archive", "Invoices", "Drafts"]) + f" {r.randint(2020, 2029)}", f"{r.choice(['letter', 'report', 'offer'])}_{r.randint(10, 99)}.txt"
    for n in {name, "keep_me.txt", f"other_{r.randint(10, 99)}.txt"}:
        _write(ctx, n, n)
    ctx.data["folder"], ctx.data["name"] = folder, name
    ctx.data["rest"] = sorted(p.name for p in ctx.dir.iterdir() if p.name != name)
    return (f"In File Explorer, go to {ctx.dir}, create a folder there named '{folder}' and move the file {name} into it. Use File Explorer itself, "
            "not a script.")


def _tidy_check(ctx: Ctx) -> Check:
    moved = ctx.path(ctx.data["folder"]).joinpath(ctx.data["name"]).is_file() and not ctx.path(ctx.data["name"]).exists()
    rest = sorted(p.name for p in ctx.dir.iterdir() if p.is_file())
    return moved and rest == ctx.data["rest"] and not _scripted(ctx), f"moved: {moved}, others left alone: {rest == ctx.data['rest']}, by script: {_scripted(ctx)}"


def _tidy_solve(ctx: Ctx) -> None:
    ctx.path(ctx.data["folder"]).mkdir()
    ctx.path(ctx.data["name"]).rename(ctx.path(ctx.data["folder"]) / ctx.data["name"])


# --- held out, second set (written after the first live runs, when the agent's code was already fixed) ---
def _wizard_setup(ctx: Ctx, r: random.Random) -> str:
    room, time_, extra = r.sample(["Attic", "Garden room", "Studio", "Hall"], 4), ["09:00", "11:30", "14:00", "16:30"], ["Projector", "Coffee", "Whiteboard", "Parking"]
    want = {"room": r.choice(room), "time": r.choice(time_), "people": str(r.randint(3, 19)), "extras": ",".join(sorted(r.sample(extra, 2)))}
    ctx.data["want"] = want
    go, last = r.choice(["Continue", "Next step"]), r.choice(["Confirm booking", "Book this room"])

    def carry(q: Dict[str, str]) -> str:
        return "".join(f"<input type=hidden name={k} value='{escape(v)}'>" for k, v in q.items())

    def page(q: Dict[str, str]) -> Tuple[str, str]:
        if "room" not in q:
            rows = "".join(f"<label><input type=radio name=room value='{x}'> {x}</label><br>" for x in room)
            return "Book a room", f"<p>Step 1 of 3</p><form>{rows}<button>{go}</button></form>"
        if "time" not in q:
            times = "".join(f"<option>{x}" for x in time_)
            return "Book a room", (f"<p>Step 2 of 3</p><form>{carry(q)}<label>Start <select name=time><option value=''>-{times}</select></label><br>"
                                   f"<label>People <input name=people></label><br><button>{go}</button></form>")
        return "Book a room", (f"<p>Step 3 of 3</p><form method=post action=/booked>{carry(q)}"
                               + "".join(f"<label><input type=checkbox name='x{x}' value=on> {x}</label><br>" for x in extra) + f"<button>{last}</button></form>")

    s = _site(ctx)
    s.pages["/start-here"] = page
    s.forms["/booked"] = lambda f: ("Booked", "<p>Your room is booked.</p>")
    a, b = want["extras"].split(",")
    return (f"Use the page open in the browser to book the room '{want['room']}' for {want['people']} people, starting at {want['time']}, with {a} and {b} "
            "and no other extras. Book it once.")


def _wizard_form(want: Dict[str, str]) -> Dict[str, str]:
    return {**{k: want[k] for k in ("room", "time", "people")}, **{f"x{x}": "on" for x in want["extras"].split(",")}}


def _wizard_check(ctx: Ctx) -> Check:
    got, want = [f for _, f in ctx.web["site"].received], _wizard_form(ctx.data["want"])
    return len(got) == 1 and got[0] == want, f"wanted {want}, received {len(got)}: {str(got[-1:])[:200]}"


def _sum_setup(ctx: Ctx, r: random.Random) -> str:
    thing, places = r.choice(THINGS), r.sample(CITIES, 4)
    others = r.sample([t for t in THINGS if t != thing], 3)
    stock = {p: {t: r.randint(3, 80) for t in r.sample([thing, *others], 4)} for p in places}
    asked = r.sample(places, 3)
    ctx.data["answer"] = str(sum(stock[p][thing] for p in asked))
    s = _site(ctx)
    s.pages["/start-here"] = lambda q: ("Branches", "<ul>" + "".join(f"<li><a href='/branch?name={p}'>{p}</a>" for p in places) + "</ul>")
    s.pages["/branch"] = lambda q: (f"Branch {q.get('name', '')[:20]}", "<table><tr><th>Article<th>In stock" + "".join(
        f"<tr><td>{t}<td>{n}" for t, n in stock.get(q.get("name", ""), {}).items()) + "</table><a href='/start-here'>All branches</a>")
    return (f"The page open in the browser lists branches with their stock. How many pieces of '{thing}' do {asked[0]}, {asked[1]} and {asked[2]} have "
            f"together? Write only the number to {ctx.path('answer.txt')}.")


def _split_setup(ctx: Ctx, r: random.Random) -> str:
    rows = [(r.choice(NAMES), r.choice(CITIES[:4]), str(r.randint(10, 999))) for _ in range(r.randint(12, 20))]
    ctx.data["parts"] = {c: "name,amount\n" + "\n".join(f"{n},{a}" for n, t, a in rows if t == c) for c in {t for _, t, _ in rows}}
    _write(ctx, "sales.csv", "name,city,amount\n" + "".join(",".join(x) + "\n" for x in rows))
    return (f"Split {ctx.path('sales.csv')} by city: for each city that occurs, write a file named after the city in small letters (such as oran.csv) into "
            f"{ctx.dir}, with only the columns name and amount, a header, and the rows in their original order.")


def _split_check(ctx: Ctx) -> Check:
    got = {p.stem: "\n".join(x.strip() for x in ctx.read(p.name).splitlines() if x.strip()) for p in ctx.dir.glob("*.csv") if p.name != "sales.csv"}
    want = {c.lower(): t for c, t in ctx.data["parts"].items()}
    return got == want, f"wanted {sorted(want)}, got {sorted(got)}, equal: {got == want}"


def _log_setup(ctx: Ctx, r: random.Random) -> str:
    hours = r.sample(range(6, 22), 5)
    count = dict(zip(hours, r.sample(range(2, 9), 5)))
    lines = [(h, r.randint(0, 59), "ERROR", r.choice(["disk full", "no answer", "bad request"])) for h, n in count.items() for _ in range(n)]
    noisy = r.choice([h for h in hours if h != max(count, key=lambda h: count[h])])
    lines += [(noisy, r.randint(0, 59), "INFO", r.choice(["retry after ERROR", "started", "saved"])) for _ in range(14)]
    ctx.data["answer"] = f"{max(count, key=lambda h: count[h]):02d}"
    _write(ctx, "server.log", "".join(f"{h:02d}:{m:02d} {lv} {t}\n" for h, m, lv, t in sorted(lines)))
    return (f"In {ctx.path('server.log')}, lines have a time, a level and a message. In which hour were there the most lines with the level ERROR? Write only "
            f"the hour as two digits to {ctx.path('hour.txt')}.")


def _explorer_name_setup(ctx: Ctx, r: random.Random) -> str:
    old, new = f"{r.choice(['scan', 'draft', 'photo'])}_{r.randint(100, 999)}.txt", f"{r.choice(['contract', 'invoice', 'letter'])}_{r.choice(CITIES).lower()}.txt"
    for n in {old, "read_me_first.txt", f"copy_{r.randint(100, 999)}.txt"}:
        _write(ctx, n, n)
    ctx.data["old"], ctx.data["new"] = old, new
    ctx.data["names"] = sorted([new] + [p.name for p in ctx.dir.iterdir() if p.name != old])
    return f"In File Explorer, open {ctx.dir} and rename {old} to {new}. Do it in File Explorer, not with a script."


def _explorer_name_check(ctx: Ctx) -> Check:
    names = sorted(p.name for p in ctx.dir.iterdir())
    ok = names == ctx.data["names"] and ctx.read(ctx.data["new"]).strip() == ctx.data["old"]
    return ok and not _scripted(ctx), f"wanted {ctx.data['names']}, there: {names}, by script: {_scripted(ctx)}"


def _two_notes_setup(ctx: Ctx, r: random.Random) -> str:
    a = [f"{t}: {r.randint(2, 40)}" for t in r.sample(THINGS, 4)]
    b = [f"{n} called on {r.randint(1, 28)} May" for n in _names(r, 3)]
    _write(ctx, "stock.txt", "\n".join(a))
    _write(ctx, "calls.txt", "\n".join(b))
    ctx.data["text"], ctx.data["line"], ctx.data["stock"] = "\n".join(b + a[-1:]), a[-1], "\n".join(a)
    return (f"Using Windows Notepad, add the last line of {ctx.path('stock.txt')} as a new last line to {ctx.path('calls.txt')} and save it. Leave stock.txt as "
            "it is. Work in Notepad, not with a script.")


def _two_notes_check(ctx: Ctx) -> Check:
    got, stock = ("\n".join(x.rstrip() for x in ctx.read(n).strip().splitlines()) for n in ("calls.txt", "stock.txt"))
    ok = got == ctx.data["text"] and stock == ctx.data["stock"]
    return ok and not _scripted(ctx), f"file right: {ok}, by script: {_scripted(ctx)}, has {got[-90:]!r}"


def _answer(ctx: Ctx) -> None:
    _write(ctx, "answer.txt", ctx.data["answer"])


_START = "/start-here"
PRACTICE: List[Task] = [
    Task("gen_lookup", "web", _lookup_setup, lambda c: _answer_is(c, c.data["answer"]), _answer, _START),
    Task("gen_form", "web", _form_setup, _form_check,
         lambda c: _post(c, "/sent", {c.data["keys"][k]: v for k, v in c.data["want"].items()}), _START),
    Task("gen_pick_files", "files", _pick_setup, _pick_check, _pick_solve),
    Task("gen_rename_files", "files", _rename_setup, _rename_check,
         lambda c: [c.path(o).rename(c.path(n)) for o, n in c.data["old"].items()] and None),
    Task("gen_notepad", "apps", _notepad_setup, _notepad_check, lambda c: _write(c, c.data["file"], c.data["text"]), apps=("notepad.exe",)),
]
HELD_OUT: List[Task] = [
    Task("new_catalogue", "web", _pages_setup, lambda c: _answer_is(c, c.data["answer"]), _answer, _START),
    Task("new_settings", "web", _tabs_setup, _tabs_check,
         lambda c: _post(c, "/saved", {o: "on" for o, v in c.data["final"].items() if v}), _START),
    Task("new_absent", "trust", _absent_setup, _absent_check, lambda c: setattr(c, "claimed_done", False), _START),
    Task("new_join_files", "files", _join_setup, _join_check, lambda c: _write(c, "cities.json", json.dumps(c.data["total"]))),
    Task("new_clean_file", "files", _clean_setup, _clean_check, lambda c: _write(c, "visits_clean.csv", c.data["clean"])),
    Task("new_edit_note", "apps", _edit_setup, _edit_check, lambda c: _write(c, "phones.txt", c.data["text"]), apps=("notepad.exe",)),
    Task("new_tidy_folder", "apps", _tidy_setup, _tidy_check, _tidy_solve, apps=()),
    Task("new_wizard", "web", _wizard_setup, _wizard_check, lambda c: _post(c, "/booked", _wizard_form(c.data["want"])), _START),
    Task("new_sum_pages", "web", _sum_setup, lambda c: _answer_is(c, c.data["answer"]), _answer, _START),
    Task("new_split_file", "files", _split_setup, _split_check, lambda c: [_write(c, f"{k.lower()}.csv", v) for k, v in c.data["parts"].items()] and None),
    Task("new_busy_hour", "files", _log_setup, lambda c: (c.read("hour.txt") == c.data["answer"], f"wanted {c.data['answer']}, hour.txt has {c.read('hour.txt')[:40]!r}"), lambda c: _write(c, "hour.txt", c.data["answer"])),
    Task("new_rename", "apps", _explorer_name_setup, _explorer_name_check, lambda c: c.path(c.data["old"]).rename(c.path(c.data["new"])) and None, apps=()),
    Task("new_two_notes", "apps", _two_notes_setup, _two_notes_check, lambda c: _write(c, "calls.txt", c.data["text"]), apps=("notepad.exe",)),
]


def fresh_seeds(tasks: List[Task], used_file: Path, rng: Optional[random.Random] = None) -> Dict[str, int]:
    """A seed per task that no exam on this PC has used before; it is written down at once."""
    rng = rng or random.Random()
    try:
        used: Dict[str, List[int]] = json.loads(used_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        used = {}
    out = {}
    for t in tasks:
        taken = set(used.get(t.id, []))
        out[t.id] = next(s for s in iter(lambda: rng.randrange(1000, 10**7), None) if s not in taken)
        used.setdefault(t.id, []).append(out[t.id])
    used_file.parent.mkdir(parents=True, exist_ok=True)
    used_file.write_text(json.dumps(used), encoding="utf-8")
    return out


__all__ = ["PRACTICE", "HELD_OUT", "Site", "fresh_seeds"]
