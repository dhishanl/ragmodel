# Python Tips & Shortcuts

## Virtual Environments
Always isolate project dependencies using `python3 -m venv .venv` and activate it with `source .venv/bin/activate` on macOS or Linux.

## Reading Files Cleanly
Use `pathlib.Path.read_text(encoding="utf-8")` instead of nested `open()` blocks for simple file reads.

## Dictionaries & Counting
When counting word frequencies, `collections.Counter` is much cleaner and faster than manually checking `if key in dict`.
For sorting items by score descending, pass `key=lambda item: item.score, reverse=True`.
