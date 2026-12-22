"""Words meant for the dog himself ("go to the top left and dance"), and what he knows about himself.

`parse` answers in microseconds, and only when every word is understood. Anything else is left to the voice model, which has
the same abilities as tools (dog_action, own_setting, about_yourself). While he works, or a game runs, only words that can be
about nothing but the dog on the screen count: "jump" may be for the game and "bigger" for the drawing.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from dog_body import PLACES
from user_intent import _words

Command = Tuple[str, str, str]  # action, place, window. Besides dog_body.ACTIONS: pause, resume, mute, unmute

_LEAD = re.compile(r"^(?:hey|hi|ok|okay|yo|so|now|please|just|oh|no|and|then|well|alright|(?:can|could|would|will) (?:you|u)|i want you to|i need you to|"
                   r"go ahead and|doggo|doggy|dog|puppy|buddy|gemini|allez|bon|alors|maintenant|peux tu|tu peux|tu pourrais|est ce que tu peux|"
                   r"le chien|mon chien|chien|s il te plait|sil te plait|stp) (?=.)")
_TAIL = re.compile(r"(?<=.) (?:please|now|right now|for me|doggo|doggy|dog|puppy|buddy|boy|again|a bit|a little|a little bit|stp|s il te plait|"
                   r"sil te plait|maintenant|un peu|le chien|mon chien|encore)$")
_SPLIT = re.compile(r" (?:and then|and|then|after that|et puis|et|puis|ensuite) ")

_SCREEN = r"(?: (?:of|on) (?:the |my )?screen| de l ?ecran)"
_H = {"left": "left", "right": "right", "gauche": "left", "droite": "right"}
_V = {"top": "top", "upper": "top", "bottom": "bottom", "lower": "bottom", "haut": "top", "bas": "bottom"}
_CORNER = re.compile(rf"(?:(?:the|my) )?(?:(?P<v>top|upper|bottom|lower)(?: hand)? (?P<h>left|right)|(?P<h2>left|right) (?P<v2>top|bottom)|"
                     rf"(?:coin )?(?:en )?(?P<v3>haut|bas) (?:a )?(?:la )?(?P<h3>gauche|droite))(?: hand)?(?: corner| side)?(?P<s>{_SCREEN})?$")
_SIDE = re.compile(rf"(?:(?:the|my|la) )?(?:(?P<h>left|right|gauche|droite)|(?P<m>middle|center|centre|milieu)|(?P<o>other|opposite|autre)(?= side| cote)|"
                   rf"(?P<v>top|bottom|haut|bas))(?: hand)?(?: side| edge| cote)?(?P<s>{_SCREEN})?$")
_GO = re.compile(r"^(?P<verb>go|move|walk|run|jump|head|hop|come|get|fly|climb|sit|sleep|lie|lay|stay|stand|wait|dance|va|vas|deplace|marche|cours|saute|viens)"
                 r"(?: yourself| toi)?(?: over| back| up| down| dormir| te mettre)?(?: to| in| into| at| on| onto| a| au| dans| sur| en(?= haut| bas))?(?= )(?P<rest> .+)$")
_THERE = {"sit": "sit", "sleep": "sleep", "lie": "laydown", "lay": "laydown", "dance": "dance"}  # "sit in the corner"

_SIT_ON = re.compile(r"^(?P<verb>sit|sit down|go sit|hop|jump|climb|get|perch|assieds toi|assis toi|assis|va t asseoir|monte) (?:(?:up|down) )?"
                     r"(?:on(?: top of)?|onto|upon|sur) (?:(?:the|my|la|le|l|ma|mon) )?(?P<what>.+?)(?: (?:window|app|application|page|fenetre))?$")
_WINDOWISH = re.compile(r"\b(?:window|app|application|fenetre)$")
_ANY_WINDOW = {"window", "a window", "this", "that", "it", "this window", "that window", "any window", "une fenetre", "fenetre", "cette fenetre", "top"}
_FLOOR = {"floor", "ground", "taskbar", "task bar", "sol", "barre des taches"}

_MOUSE = r"(?:my |the |la |ma |le |mon )?(?:mouse|cursor|pointer|souris|curseur)"
# (words, action, only about the dog on the screen whatever else is going on)
_PHRASES: List[Tuple[re.Pattern[str], str, bool]] = [(re.compile(rf"^(?:{p})$"), a, s) for p, a, s in [
    (rf"(?:come )?follow {_MOUSE}|suis {_MOUSE}", "follow", True),
    (r"(?:come )?follow me|come with me|suis moi", "follow", False),
    (rf"stop (?:following|chasing) (?:me|{_MOUSE})|(?:do not|dont) follow (?:me|{_MOUSE})|arrete de me suivre|ne me suis plus", "stay", False),
    (r"stay|stay (?:here|there|still|put|right there|where you are)|(?:do not|dont) move|freeze|stand still|sit still|stop (?:moving|walking|running) around|"
     r"stop wandering(?: around)?|reste(?: la| ici)?|ne bouge (?:plus|pas)|bouge (?:plus|pas)", "stay", False),
    (r"come(?: over)? here|come|come to me|come (?:back )?to (?:my |the )?(?:mouse|cursor|pointer)|come closer|viens(?: ici| la| vers moi)?", "come", False),
    (r"show yourself|montre toi", "back", True),
    (r"come back|come out|where did you go|reviens", "back", False),
    (r"wander(?: around)?|walk around|go for a walk|roam(?: around)?|look around|you can (?:move|walk|wander)(?: around)?(?: again)?|move around|explore|promene toi|"
     r"va te promener|balade toi", "wander", False),
    (r"(?:move|get|go|step)(?: yourself)? (?:out of (?:the|my) way|aside)|out of (?:the|my) way|(?:you are|youre|your) in (?:the|my) way|"
     r"(?:you are|youre|your) blocking (?:my view|the screen|it|this|me)|pousse toi|ecarte toi|tu genes|tu me genes|degage", "aside", True),
    (r"hide yourself|go hide|cache toi", "hide", True),
    (r"go away|hide|disappear|leave me alone|disparais|va t en", "hide", False),
    (r"(?:get|be|become|grow|make yourself|you should be)(?: a lot| much)? (?:bigger|larger)|grow|(?:you are|youre|your) too (?:small|tiny|little)|"
     r"(?:deviens|sois) plus grand|grandis", "bigger", True),
    (r"plus grand", "bigger", False),
    (r"plus petit", "smaller", False),
    (r"(?:get|be|become|make yourself|you should be)(?: a lot| much)? (?:smaller|tinier)|shrink|(?:you are|youre|your) too (?:big|large|huge)|"
     r"(?:deviens|sois) plus petit|rapetisse", "smaller", True),
    (r"(?:go back to |be |get back to )?(?:your )?normal size|(?:go back to |reset )?your (?:normal |usual |original )?size|taille normale", "normal_size", True),
    (r"sit|sit down|have a seat|take a seat|assis|assieds toi|assis toi", "sit", False),
    (r"(?:lie|lay) down|down boy|couche|couche toi|allonge toi", "laydown", False),
    (r"(?:go to |go )?sleep|(?:take|have) a (?:nap|rest)|nap|go to bed|good night|dors|va dormir|fais (?:la|une) sieste|bonne nuit", "sleep", False),
    (r"stop (?:dancing|jumping|playing(?: around)?|running(?: around)?|being silly|fooling around|sleeping)|arrete de (?:danser|sauter|courir|jouer|dormir)", "wake", False),
    (r"wake up|get up|stand up|on your feet|reveille toi|leve toi|debout", "wake", False),
    (r"(?:play |go )?fetch|play fetch with me|play with (?:the|your) ball|catch(?: the ball)?|play ball|va chercher|joue a la balle", "fetch", False),
    (r"dance|do a (?:little )?dance|danse", "dance", False),
    (r"jump|hop|do a jump|saute", "jump", False),
    (r"run around|cours", "run", False),
    (r"be (?:silly|goofy|funny)|(?:do|make) (?:something|a) (?:silly|funny)(?: face)?|make a face|fais (?:le fou|une grimace)", "silly", False),
    (r"(?:do|show me) (?:a|another|some|your) tricks?|do something(?: fun| cool)?|fais un tour", "trick", False),
    (r"(?:good|great|nice) (?:boy|dog|doggo|job)(?: doggo| dog)?|well done(?: dog| doggo)?|who is a good boy|whos a good boy|bon chien|bravo", "cheer", False),
    (r"pause yourself", "pause", True),
    (r"take a break|fais une pause", "pause", False),
    (r"unpause(?: yourself)?|resume yourself", "resume", True),
    (r"mute yourself|(?:mute|turn off|switch off) (?:the |your |my )?(?:mic|microphone)|stop listening|coupe le micro", "mute", True),
    (r"unmute yourself|(?:unmute|turn on|switch on) (?:the |your |my )?(?:mic|microphone)|start listening|listen to me|remets le micro", "unmute", True),
]]
_GO_ON = re.compile(r"^(?:resume|continue|go on|keep going|carry on|reprends|continue(?:r|z)?|vas y)$")


def _place(text: str) -> Tuple[str, bool]:
    """(place, names it so exactly that it can only be on the screen)."""
    m = _CORNER.match(text)
    if m:
        v, h = m["v"] or m["v2"] or m["v3"], m["h"] or m["h2"] or m["h3"]
        return f"{_V[v]} {_H[h]}", bool(m["s"])
    m = _SIDE.match(text)
    if not m:
        return "", False
    place = _H.get(m["h"] or "", "") or ("middle" if m["m"] else "other side" if m["o"] else _V.get(m["v"] or "", ""))
    return place, bool(m["s"])


def _one(text: str, busy: bool, paused: bool, hidden: bool) -> Optional[List[Command]]:
    while True:
        if paused and _GO_ON.match(text):
            return [("resume", "", "")]
        for pattern, action, only_him in _PHRASES:
            if pattern.match(text) and (only_him or not busy or (action == "back" and hidden)):
                return [({"back": "show" if hidden else "come"}.get(action, action), "", "")]
        m = _SIT_ON.match(text)
        if m and not busy and (m["verb"] not in {"hop", "jump", "climb", "get", "monte"} or _WINDOWISH.search(text) or m["what"] in _ANY_WINDOW):
            what = m["what"].strip()
            if what in _FLOOR:
                return [("go", "bottom", ""), ("sit", "", "")]
            if not _place(what)[0] and len(what.split()) <= 3 and not re.search(r"\b(?:and|then|et|puis|about)\b", what):
                return [("sit", "", "window" if what in _ANY_WINDOW else what)]
        m = _GO.match(text)
        if m:
            place, on_screen = _place(m["rest"].strip())
            # "go to the top" of a page is scrolling; "left" in a game is a step to the left
            if place and (on_screen or (not busy and place not in {"top", "bottom"})):
                then = _THERE.get(m["verb"])
                return [("go", place, "")] + ([(then, "", "")] if then else [])
        shorter = _LEAD.sub("", text, count=1)
        if shorter == text:
            shorter = _TAIL.sub("", text, count=1)
        if shorter == text:
            return None
        text = shorter


def parse(text: str, busy: bool = False, paused: bool = False, hidden: bool = False) -> List[Command]:
    """What the dog is asked to do, in order; empty when this is not (only) about him."""
    said = _words(text)
    if not said or len(said) > 160:
        return []
    whole = _one(said, busy, paused, hidden)
    if whole:
        return whole
    parts = [p for p in _SPLIT.split(said) if p.strip()]
    if not 1 < len(parts) <= 6:
        return []
    out: List[Command] = []
    for part in parts:
        got = _one(part.strip(), busy, paused, hidden)
        if not got:
            return []
        out += got
    return out


# --- what he knows about himself ---------------------------------------------------------------------
MODES = {
    "drive": "I use your mouse and keyboard to do things",
    "background": "I click and type inside apps without moving your mouse, where the app allows it",
    "guide": "I only point at what to click; you do it yourself",
    "dry_run": "I only show what I would do; nothing is clicked or typed",
}


def controls(has_mic: bool = True, ptt: bool = False) -> Dict[str, str]:
    """Every way to control him, in his own words. Must match main._register_hotkeys and avatar_overlay."""
    mic = ("Hold F8 while you talk; the rest of the time I hear nothing." if ptt else "Press F8 or click me to mute or unmute the microphone.") if has_mic else (
        "The microphone is off in this session, so type to me.")
    return {
        "stop": "Say or type 'stop', press Esc twice, or click ■ Stop above my head. That ends what I'm doing.",
        "pause": "Press F6 or click ⏸ Pause above my head, and again to go on. I also pause by myself while you use the mouse or keyboard.",
        "talk": "Press F7 or click 💬 above my head to type to me. " + mic,
        "microphone": mic,
        "record": "F9 starts and stops recording what you do; F10 repeats the last recording.",
        "move": "Drag me, or tell me: go to the top left, come here, follow my mouse, sit on Chrome, stay, wander around, get out of the way.",
        "tricks": "Sit, lie down, sleep, dance, jump, play fetch, be silly, walk or run around. You can chain them: go to the top left and dance.",
        "size": "Say 'get bigger', 'get smaller' or 'normal size', or right-click me and choose Size.",
        "hide": "Say 'hide'. 'Come back' or F7 brings me back.",
        "menu": "Right-click me for all of this as a menu.",
        "mode": "Right-click me and choose Cycle mode, or type /mode drive, background, guide or dry_run.",
        "quit": "Press Ctrl+Alt+Esc, or right-click me and choose Close avatar. That closes me completely.",
    }


_HOW = r"(?:how (?:do|can|to|would|should) ?(?:i|you|we)?|what(?: is|s)? (?:the )?(?:key|button|shortcut)(?: to| for)?|comment(?: je| on| te)?(?: fais pour| peux)?)"
_ASKED: List[Tuple[re.Pattern[str], str]] = [(re.compile(rf"^(?:{p})$"), topic) for p, topic in [
    (rf"{_HOW} (?:make you )?(?:stop|cancel|interrupt|arreter)(?: you| it| this| te| what you are doing)?|comment (?:je )?t ?arreter?", "stop"),
    (rf"{_HOW} (?:make you )?(?:pause|unpause|resume)(?: you)?", "pause"),
    (rf"{_HOW} (?:type|talk|write|speak|chat)(?: to| with) you", "talk"),
    (rf"{_HOW} (?:mute|unmute)(?: you| the mic| the microphone)?", "microphone"),
    (rf"{_HOW} (?:record|automate)(?: you| something| a task| a workflow)?", "record"),
    (rf"{_HOW} (?:move|drag) you(?: around)?", "move"),
    (rf"{_HOW} (?:make you (?:bigger|smaller)|resize you|change your size)", "size"),
    (rf"{_HOW} (?:hide you|make you (?:disappear|hide|go away))|{_HOW} (?:bring|get) you back", "hide"),
    (rf"{_HOW} (?:close|quit|exit|kill|shut down|turn off)(?: you)?(?: down| off| completely)?|{_HOW} (?:close|quit|shut|turn) you(?: down| off)?", "quit"),
    (r"what tricks (?:can you do|do you know)|(?:which|what) (?:animations|moves|tricks) (?:do you have|can you do)", "tricks"),
    (r"what (?:are|is) your (?:controls|shortcuts|keys|buttons|hotkeys)|(?:show me )?your (?:controls|shortcuts)|how do i control you|how can i control you", "keys"),
    (r"why (?:are|did) you (?:paused?|stop(?:ped)?|stopping|not moving|not doing anything|waiting|just standing there)|why (?:have|did) you (?:stop|stopped|pause|paused)", "why"),
    (r"where are you|ou es tu|t es ou|tu es ou", "where"),
    (r"what are you doing(?: now| right now)?|tu fais quoi|que fais tu|qu est ce que tu fais", "doing"),
    (r"(?:which|what) mode are you in|what is your mode", "in_mode"),
]]


def topic_asked(text: str) -> str:
    """The question about himself in these words, or ''."""
    said = _words(text)
    said = re.sub(r"^(?:hey|ok|okay|so|and|doggo|dog|buddy|please|tell me) (?=.)", "", re.sub(r" (?:doggo|dog|buddy|please|again)$", "", said))
    return next((topic for pattern, topic in _ASKED if pattern.match(said)), "")


def answer(topic: str, about: Dict[str, Any]) -> str:
    """A true answer from his present state (`about` is LiveComputerUseAgent.about_yourself())."""
    keys, dog = about.get("controls") or {}, about.get("on_screen") or {}
    if topic in keys:
        return keys[topic]
    if topic == "keys":
        return "F6 pause, Esc twice stop, F7 type, " + ("F8 microphone, " if about.get("microphone") != "off in this session" else "") + (
            "F9 record, F10 replay, Ctrl+Alt+Esc quit. Right-click me for the rest.")
    if topic == "why":
        return about.get("paused_because") or about.get("last_stop") or ("I'm not paused. " + (
            f"I'm working on: {about['working_on']}" if about.get("working_on") else "I'm waiting for you to ask me something."))
    if topic == "where":
        return "I'm hiding. Say 'come back' or press F7." if not dog.get("visible") else f"I'm at the {dog.get('place')} of your screen, {dog.get('doing')}."
    if topic == "doing":
        return f"I'm working on: {about['working_on']}" if about.get("working_on") else f"Nothing for you right now. I'm {dog.get('doing', 'here')}."
    if topic == "in_mode":
        return f"{about.get('mode')}: {MODES.get(str(about.get('mode')), '')}."
    return ""


__all__ = ["MODES", "PLACES", "answer", "controls", "parse", "topic_asked"]
