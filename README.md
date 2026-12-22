<p align="center"><img src="docs/doggo.png" alt="Doggo, a cartoon dog in a blue hoodie" height="220"></p>

# Doggo

Doggo is a dog who lives on your Windows desktop and does things on your PC when you ask. You talk or type to him; he looks at the screen, uses the mouse and keyboard, and checks whether it worked.

> "Open the invoice in my Downloads and tell me the total."
> "Fill in this form with the details from the spreadsheet."
> "Go sit on that window."

He runs on Google's Gemini with **your own key**. There is no Doggo account and no Doggo server.

![The welcome, the choice of how to talk to him, and an example conversation](docs/window.png)

**This is an early version (0.1).** He makes mistakes. Watch him, and don't let him work alone on anything important.

## Install

You need Windows 10 or 11 (64-bit), an internet connection and a [Gemini key](https://aistudio.google.com/apikey).

1. Download the newest `Doggo-Setup` file from the Releases page and start it. The installer isn't signed yet, so Windows may show a blue warning: choose **More info**, then **Run anyway**, if you trust this project.
2. Doggo asks for your key, tests it, and asks how you want to talk to him.
3. Press **Wake Doggo**.

Google's free plan has daily limits. You can enter up to 10 keys; he goes on with the next one when a limit is reached.

## You're in charge

| To | Do this |
| --- | --- |
| Stop him at once | Press **Esc** twice |
| Make him wait | Move the mouse or type. He goes on when you've been still for 3 seconds |
| Pause and go on | **F6** |
| Type to him from anywhere | **F7** |
| Turn the microphone off and on | **F8** (or hold it to talk, if you chose that) |
| Teach him a task by showing it | **F9** to begin and to end, **F10** to repeat it |
| Close him | **Ctrl+Alt+Esc** |

He just does what you ask. He stops for a yes only before serious things: paying, deleting for good, passwords, commands that reach the network or change Windows, and deleting or sending something you didn't ask for. In Settings you can have him ask more or less. When he replaces a file, the old one is kept in `logs/replaced_files`. He always refuses destructive system commands. This check goes by names, windows and keys, so an unlabelled button can get past it.

## What leaves your PC

- While Doggo is awake, pictures of your screen, and your voice when the microphone is on, go to Google's Gemini.
- On Google's free plan, [Google may use this to improve its products, and people may read it](https://ai.google.dev/gemini-api/terms). Don't show him anything confidential.
- You can hide windows from him by words in their title, or let him see only one app (Settings, Privacy).
- Your keys are encrypted for your Windows account and are only sent to Google.
- His memory and logs stay in `%LOCALAPPDATA%\Doggo`. The logs contain pictures of your screen and are deleted after 14 days, the kept files too. The uninstaller asks whether to delete them.

## How well does he work?

`exam.py` gives him real tasks on a real PC (files, forms, web pages, spreadsheets, drawing) and lets code check the result, not the dog. In the three latest runs, on one PC in December 2026, he passed 15 of 20 tasks. Known weak spots: editing in Notepad with many tabs open, and pages or apps whose buttons have no names. A task takes from a few seconds to a few minutes.

## Run it from source

```powershell
pip install -r requirements.txt
python launcher_gui.py
```

You need Python 3.11 or newer. From source, everything he keeps stays in the project folder. Keys can be entered in the app, or put in a `.env` file (copy `.env.example`).

```powershell
python main.py --goal "Open Notepad and write a shopping list" --no-audio   # one task, without the window
python run_tests.py                                                         # all unit tests, in parallel
python exam.py --list                                                       # the real tasks
python exam.py --run                                                        # do them: takes over your mouse and keyboard
python packaging/build_app.py                                               # the Windows app and its installer (needs PyInstaller and Inno Setup 6)
```

He can also be used by other programs: `python main.py --mcp` is an MCP server.

## How it's made

| Part | Files |
| --- | --- |
| The window, the welcome, settings and keys | `doggo_window.py`, `doggo_welcome.py`, `app_settings.py`, `key_store.py`, `agent_process.py` |
| The dog on the screen | `avatar_overlay.py`, `dog_body.py`, `dog_commands.py` |
| Voice, and what your words mean | `live_agent.py`, `user_intent.py`, `audio_io.py` |
| Planning several steps, doing them and checking each one on the PC | `program_loop.py`, `plan_program.py`, `program_runner.py` |
| One step at a time, when a plan doesn't fit | `decision2_driver.py`, `decision2_client.py` |
| Seeing: Windows' own list of controls, web pages, reading text in pictures | `win_bridge.py`, `browser_dom.py`, `local_ocr.py`, `omniparser_bridge.py` |
| Mouse, keyboard, and noticing yours | `win_input.py`, `motor_controller.py`, `human_guard.py` |
| Asking first, refusing, stopping | `safety_gate.py`, `programmatic_tools.py` |
| Is it really done? | `goal_contract.py`, `success_judge.py` |
| Learning from what worked | `app_map.py`, `program_skills.py`, `route_memory.py`, `workflow_recorder.py` |

Three models work together: `gemini-3.1-flash-lite` plans, `gemini-decision-2` chooses between prepared options, and `gemini-4-live` listens and talks.

The optional browser extension in `chrome_extension` lets him read the page you have open directly: open `chrome://extensions`, turn on developer mode and load the folder.

## Help out

Problems and ideas are welcome as issues. Read a log before you attach it: it contains what you asked him, and the pictures next to it show your screen. For code, please run `python run_tests.py` first. Found a way to make him do something without asking? See [SECURITY.md](SECURITY.md).

## Licence

[MIT](LICENSE). It builds on ideas and code from [Freefall](https://github.com/walidboulanouar/freefall) (MIT); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Doggo is not made or endorsed by Google.
