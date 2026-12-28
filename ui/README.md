# UI

A [Gradio](https://www.gradio.app/) front-end for the comic-localizer pipeline.
The plugins in the [registry](../config/README.md) show up with their options, also
[your own](../config/README.md#add-your-own-plugin). Color detectors have no menu here. Set
them in a file for the CLI.

## Install

```bash
uv sync
```

## Usage

```bash
uv run python gradio_app.py     # opens a browser tab on http://localhost:5000
```

or `poe start`.

Pick a plugin per stage (detector / segmenter / cleaner, plus OCR / translator /
drawer in Translate mode), fill in its options, upload a page, and hit **Run**.
The result comes back as a before/after slider.

**Save config** downloads the current selection as a `pipeline:` YAML; **Load
config** restores it. The CLI reads the same files.
