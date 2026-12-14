"""Collect the local presentation assets for the browser build."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import markdown2
import nicegui

if __name__ == "__main__":
    content = Path(__file__).resolve().parents[1] / "content"
    strings = json.loads((content / "strings.json").read_text())
    help_html = {
        lang: {
            topic: markdown2.markdown(
                words[f"help.{topic}.body"], extras=["fenced-code-blocks", "tables"]
            )
            for topic in ("workflow", "input", "output")
        }
        for lang, words in strings.items()
    }
    print(
        json.dumps(
            {
                "styles": str(Path(nicegui.__file__).parent / "static"),
                "presentation": {
                    **json.loads((content / "presentation.json").read_text()),
                    "help": help_html,
                },
            }
        )
    )
