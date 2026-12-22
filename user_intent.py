"""What the user's words mean for the agent, decided locally in microseconds: a stop, a task, or just talk.

2026-12-22: a stop used to be any sentence containing "stop", "pause" or "cancel". So "pause the video", "cancel my
order" or "keep going, don't stop" ended the running task and blocked every action for 4.5 seconds.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

# English and French (the user's Windows is French); accents are removed before matching.
_STOP_PHRASES = (
    "never mind", "nevermind", "forget it", "forget about it", "step back", "hold on", "that is enough", "thats enough",
    "enough", "i will do it", "ill do it", "let me do it", "laisse tomber", "ca suffit", "je vais le faire", "laisse moi faire",
    "stop", "stopp", "stoppe", "cancel", "abort", "halt", "pause", "wait", "quit it", "arrete", "arretez", "arreter", "annule",
    "annuler", "annulez", "attends", "attend",
)
# Words that only decorate a stop: "ok stop it please", "no wait stop what you're doing right now".
_FILLER = set(
    "ok okay hey yo please pls no nope now just um uh so well alright all right doggo dog agent gemini claude it that this "
    "everything there here immediately already for a an the moment second sec minute bit man bro dude what whatever you are youre "
    "re your is myself me doing work working going moving task tasks clicking playing drawing typing writing scrolling "
    "building trying running searching looking talking speaking again s il te vous plait tout ca ce que tu fais maintenant "
    "non oui la le un une chien toi".split()
)
_STOP_WORD = r"(?:stop|pause|cancel|wait|halt|abort|arrete\w*|annule\w*)\b"
# "don't stop", "until I say stop": the opposite of a stop. "Don't do that, stop" is still one, so only a word right before
# it can negate it.
_NEGATED = re.compile(r"\b(?:do not|dont|never|without|not|wont|doesnt|didnt|cant|ne|sans)\s+(?:(?:ever|just|you|please|even)\s+)?" + _STOP_WORD
                      + r"|\b(?:until|till|unless|if|when|jusqu\w*)\b(?:\s+\w+){1,3}\s+" + _STOP_WORD)
_LATER = {"when", "once", "after", "until", "till", "if", "quand", "apres", "si"}  # "stop when it is done": not now
_LATER_AT = re.compile(r"\b(?:at|in|a|dans)\s+\d")  # "stop at 10 rounds"
_HARD_STOP = {"stop", "stopp", "stoppe", "halt", "abort", "cancel", "arrete", "arretez", "annule"}
_NEW_TASK_TAIL = re.compile(r"\b(?:and|then|instead|et|puis|plutot)\b")

_REQUEST_QUESTION = re.compile(
    r"^(?:(?:hey|ok|okay|please|so|now|and)\s+)*(?:can|could|will|would|wont|cant|couldnt|wouldnt|shouldnt|why dont)\s+(?:you|u|we)\b"
    r"|^(?:tu peux|peux tu|pouvez vous|vous pouvez|tu pourrais|pourrais tu)\b"
)
_VERBS = set(
    "open go goto start launch run play draw paint write type search find look google close minimize maximize create make build "
    "send reply copy paste move delete rename save download install click press scroll fill book add remove change set put turn "
    "switch show read summarize summarise translate calculate convert sort check watch listen use continue finish fix edit "
    "chop dig swim climb mine navigate browse log sign order compare extract export print resize crop compose email message "
    "ouvre ouvrir lance lancer joue jouer dessine dessiner ecris ecrire cherche chercher trouve ferme cree creer fais faire "
    "delegate do try retry redo "
    "envoie copie colle supprime enregistre telecharge clique remplis ajoute change mets montre lis traduis calcule va".split()
)


def _words(text: str) -> str:
    t = unicodedata.normalize("NFKD", (text or "").lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"['’`]", "", t)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", t)).strip()


def is_stop(text: str, busy: bool = False, task: str = "") -> bool:
    """Does this tell the AGENT to stop? ("pause the video" is a task, "ok stop please" is a stop.)

    `busy`: something is running now, so a short sentence that starts with a clear stop word counts even when it goes on
    ("stop the game"): missing a stop is worse than stopping once too often. `task`: the running goal; words from it
    count as decoration ("stop drawing the flag" while it draws the flag)."""
    t = _words(text)
    if not t or _NEGATED.search(" " + t):
        return False
    rest = f" {t} ".replace(" at once ", " now ")
    found = False
    for p in _STOP_PHRASES:
        if f" {p} " in rest:
            found = True
            while f" {p} " in rest:
                rest = rest.replace(f" {p} ", " ", 1)
    if not found:
        return False
    task_words = set(_words(task).split()) if busy else set()
    left = [w for w in rest.split() if w not in _FILLER and w not in task_words]
    if not left:
        return True
    if not busy or _LATER & set(left) or _LATER_AT.search(rest) or _NEW_TASK_TAIL.search(rest):
        return False
    head = [w for w in t.split() if w not in _FILLER or w in _HARD_STOP]
    return bool(head) and head[0] in _HARD_STOP and len(t.split()) <= 5


def stops_then_asks(text: str) -> bool:
    """"Stop that and open Notepad": end what runs, then do the rest."""
    t = _words(text)
    head = [w for w in t.split() if w not in _FILLER or w in _HARD_STOP]
    return bool(head) and head[0] in _HARD_STOP and not _NEGATED.search(" " + t) and _has_verb(t) and len(head) >= 3


def is_plain_question(text: str) -> bool:
    """A question to answer in words. "Can you draw a cat?" is not one: it asks for work."""
    raw = (text or "").strip()
    if not raw.endswith("?"):
        return False
    t = _words(raw)
    return not (_REQUEST_QUESTION.search(t) and _has_verb(t))


def _has_verb(words: str) -> bool:
    return any(w in _VERBS for w in words.split()[:8])


def looks_like_task(text: str) -> bool:
    """Worth planning for before the voice model has decided: a request for work, not chatter or a stop."""
    t = _words(text)
    words = t.split()
    if len(words) < 2 or is_stop(text) or is_plain_question(text):
        return False
    return _has_verb(t)


_EXACT = re.compile(r"\"[^\"]{1,200}\"|(?<!\w)'[^']{2,200}'(?!\w)|[A-Za-z]:\\\S+|https?://\S+|\b[\w-]+(?:\.[\w-]+)+\b|\d+(?:[.,:]\d+)*")
_SMALL = set("the a an in on at to of for and or then it is with into from my me please go open start new some this that "
             "by using app application window browser page site website online now can could you would".split())


def exact_parts(text: str) -> List[str]:
    """Quoted text, paths, addresses, file names and numbers: two requests that differ in one of these are different."""
    return sorted({m.strip("\"'.,;:").lower() for m in _EXACT.findall(text or "") if m.strip("\"'.,;:")})


def same_exact_parts(a: str, b: str) -> bool:
    return exact_parts(a) == exact_parts(b)


_DECORATION = set("please pls the a an now hey ok okay can could would you me my so and then le la les un une stp svp".split())


def same_wording(a: str, b: str) -> bool:
    """The same request, word for word and in the same order, apart from politeness ("copy A to B" is not "copy B to A")."""
    def core(text: str) -> tuple:
        return ([w for w in _words(text).split() if w not in _DECORATION], [m.strip("\"'.,;:").lower() for m in _EXACT.findall(text or "")])

    return core(a) == core(b)


def content_words(text: str) -> set:
    return {w for w in _words(text).split() if w not in _SMALL and len(w) > 1}


def similarity(a: str, b: str) -> float:
    """Shared content words, 0..1."""
    wa, wb = content_words(a), content_words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0
