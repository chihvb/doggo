"""When does he need a yes? One place for every way he acts.

The other files find out what a step would do and whether it could matter (safety_gate, programmatic_tools). This file decides
whether that is worth a question. Forbidden steps never get here: they are refused whatever the person chose.

Levels (Settings > "Ask me first about", or ASK_BEFORE in .env):
  serious  paying, deleting for good, passwords, dangerous commands; and deleting, replacing or sending something nobody asked for
  pay      only paying and deleting for good
  careful  every step that could matter
"""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

LEVELS = ("serious", "pay", "careful")


def _words(*words: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)(?:" + "|".join(words) + r")(?!\w)", re.IGNORECASE)


_MONEY = _words("pay", "pay now", "buy", "buy now", "purchase", "place (?:your )?order", "confirm order", "order now", "transfer", "wire", "donate",
                "payer", "acheter", "commander", "passer (?:la|votre) commande", "virement", "faire un don")
_FOR_GOOD = _words("permanently", "définitivement", "empty (?:the )?(?:recycle bin|trash)", "vider la corbeille", "uninstall", "désinstaller", "reset this pc",
                   r"shift\+delete", r"ctrl\+shift\+delete", "delete (?:my |your )?account", "supprimer (?:mon|votre|le) compte")
_ACCESS = _words("authorize", "grant access", "autoriser", "password", "passcode", "mot de passe", "code pin", "password field", "unusual address")
# Fine when the person asked for it, worth a question when it comes out of nowhere (a web page may have told him to).
_LOSES = _words("delete", r"\(deletes files\)", "erase", "discard", "overwrite", "replace", "don['’]?t save", "supprimer", "effacer", "remplacer", "ne pas enregistrer")
_ASKED_TO_LOSE = re.compile(r"\b(?:delet|remov|eras|clear|clean|empty|discard|without saving|don['’]?t save|replac|overwrit|trash|get rid|updat|"
                            r"supprim|effac|enl[eè]v|vide[rsz]?\b|nettoi|sans enregistrer|remplac|[ée]cras|jet(?:er|te))", re.IGNORECASE)
_SENDS = _words("send", "publish", "post", "tweet", "envoyer", "publier", r"\(may send\)", r"ctrl\+enter", r"alt\+s")
_ASKED_TO_SEND = re.compile(r"\b(?:send|sent|repl(?:y|ies)|answer|respond|messag|mail|e-mail|text (?:him|her|them|my|mom|dad)|tell (?!me\b|us\b)|say\b|"
                            r"write (?:to|back|him|her|them)|chat|post|publish|tweet|share|comment|invite|"
                            r"envoi|envoy|r[ée]pon|[ée]cri\w* (?:à|a|au|aux|lui|leur)\b|dis[- ]|publi|partag)", re.IGNORECASE)
_SUBMITS = _words("submit", "soumettre")
_ASKED_TO_SUBMIT = re.compile(r"\b(?:submit|send|form|fill|regist|sign|appl[yi]|book|reserv|order|play|game|guess|quiz|test|vote|search|answer|"
                              r"soumet|envoy|rempli|inscri|r[ée]serv|jou|cherch|r[ée]pon)", re.IGNORECASE)
# Commands and scripts: what can't be undone, reaches the network, stops programs, or changes Windows itself.
_HARD_COMMAND = re.compile(
    r"\b(?:remove-\w+|clear-(?:content|recyclebin|disk|item\w*|eventlog)|ri|rm|rd|rmdir|del|erase|unlink)\b|"
    r"\b(?:reg(?:\.exe)?\s+(?:add|delete|import)|hk(?:lm|cu|cr|u):|set-itemproperty|new-itemproperty)|"
    r"\b(?:net1?(?:\.exe)?\s+(?:user|localgroup|share|stop|use)|netsh|schtasks|sc(?:\.exe)?\s+\w+|\w+-(?:service|scheduledtask|localuser|netfirewall\w*|mppreference))\b|"
    r"\b(?:set-executionpolicy|takeown|icacls|attrib|runas|msiexec|winget|choco|scoop|pip|npm|wusa|dism)\b|"
    r"\b(?:invoke-(?!item\b)\w+|iwr|irm|iex|curl|wget|start-bitstransfer|send-mailmessage|ssh|scp|sftp|ftp|git\s+push|add-type|new-object)\b|"
    r"\[[\w.]+\]::|\b(?:cmd|powershell|pwsh|python|py|node|wscript|cscript|mshta|rundll32|bash|wsl)(?:\.exe)?\s+[-/\w\"']|"
    r"\brobocopy\b.*/(?:mir|purge|mov)|-verb\s+runas|\\startup\\|\$profile\b|\$env:\w*(?:key|token|secret|passw)|\\(?:downloads|temp|tmp)\\[^|;]*\.exe\b|"
    r"\.(?:msi|bat|cmd|ps1|vbs|vbe|js|jse|scr|hta|reg|wsf)\b|\bpowercfg\b|\bvssadmin\b|\bkeys\.dat\b|login data|\bcookies\b", re.IGNORECASE)
_STOPS = re.compile(r"\b(?:stop-process|taskkill|spps|kill|closemainwindow)\b", re.IGNORECASE)
_ASKED_TO_STOP = re.compile(r"\b(?:clos|quit|kill|stop|end\b|exit|restart|ferm|arr[êe]t|red[ée]marr)", re.IGNORECASE)
_HARD_SCRIPT = re.compile(r"\bos\.(?:remove|unlink|rmdir|removedirs|truncate)\(|\.unlink\(|\brmdir\(|\brmtree\(|\bshutil\.move\(|\.truncate\(")


def level() -> str:
    chosen = os.environ.get("ASK_BEFORE", "").strip().lower()
    return chosen if chosen in LEVELS else "serious"


def _unasked(what: str, step: re.Pattern[str], asked: re.Pattern[str], goal: str) -> bool:
    return bool(step.search(what)) and not asked.search(goal or "")


def needs_yes(what: str, goal: str = "", at: str = "") -> bool:
    """`what`: the button, keys or text, without the window's title. `goal`: what the person asked for."""
    at = at or level()
    if at == "careful" or _MONEY.search(what) or _FOR_GOOD.search(what):
        return True
    if at == "pay":
        return False
    return (bool(_ACCESS.search(what)) or _unasked(what, _LOSES, _ASKED_TO_LOSE, goal) or _unasked(what, _SENDS, _ASKED_TO_SEND, goal)
            or _unasked(what, _SUBMITS, _ASKED_TO_SUBMIT, goal))


def command_needs_yes(command: str, goal: str = "", at: str = "") -> bool:
    """A command line, for PowerShell or the command prompt."""
    from decisions_model import deobfuscate_windows_shell

    at = at or level()
    both = f"{command}\n{deobfuscate_windows_shell(command)}"
    return at == "careful" or bool(_HARD_COMMAND.search(both)) or (at == "serious" and _unasked(both, _STOPS, _ASKED_TO_STOP, goal))


def script_needs_yes(code: str, at: str = "") -> bool:
    """A Python script that changes files (network, programs and system folders are refused before this)."""
    return (at or level()) == "careful" or bool(_HARD_SCRIPT.search(code))


def reason_needs_yes(reason: str, goal: str = "", at: str = "") -> bool:
    """The same for a sentence of safety_gate, which names the window as well: a window called "Pay" is no reason to ask."""
    at = at or level()
    if at == "careful":
        return True
    command = re.match(r"(?:Run in a terminal|Run the command line): (.*)", reason, re.DOTALL)
    if command:
        return command_needs_yes(command.group(1), goal, at)
    if reason.startswith("Press Enter in a terminal"):
        return at == "serious"
    if reason.startswith("Send in '"):
        return needs_yes("send", goal, at)
    dialog = re.match(r"(?:Click '(.*)' in|Accept) the dialog '(.*)'\.$", reason, re.DOTALL)
    if dialog:
        return needs_yes(f"{dialog.group(1) or ''} {dialog.group(2)}", goal, at)
    where = re.match(r"(Click '.*'|Press \S+(?: \([^)]*\))?|Submit the form with '.*?') (?:in '|on )", reason, re.DOTALL)
    return needs_yes(where.group(1) if where else reason, goal, at)


def keep_copy(path: str) -> str:
    """Before a file is replaced without a question: keep the old one in logs/replaced_files. Returns where, or ""."""
    from app_paths import data_dir

    try:
        old = Path(path).expanduser()
        if not old.is_file():
            return ""
        folder = data_dir() / "logs" / "replaced_files"
        folder.mkdir(parents=True, exist_ok=True)
        copy = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.monotonic_ns() % 1000000:06d}_{old.name}"
        shutil.copyfile(old, copy)
        return str(copy)
    except OSError:
        return ""
