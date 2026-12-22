# Security

Doggo controls a mouse and a keyboard and reads what is on the screen, so these matter most:

- He does something risky without asking (deletes, pays, sends, overwrites).
- A web page, document or message makes him do something his owner didn't ask for.
- A key, or something from the screen, ends up where it shouldn't.
- Something else on the PC or in the browser can give him orders.

Please report such a problem privately with **Report a vulnerability** on the repository's Security tab, not in a public issue.

What protects people today: a check before every risky action (`safety_gate.py`), stopping with Esc twice, pausing as soon as the owner moves the mouse, a fixed list of refused commands, scripts that may only write in their own folder during planned tasks, keys encrypted by Windows, and a browser bridge that only accepts an extension. None of this is a guarantee.
