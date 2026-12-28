# Localizer

This is the actual localizer, a usage example can be seen in [here](src/main.py)(but it likely wont work due to missing secrets) or in the [CLI](../cli/README.md)

## Install
```bash
uv sync
```

This default install is CPU-compatible.

### After removing ultralytics
If you installed an earlier version, `cv2` can stop working after the update. This repairs it:

```bash
uv sync --reinstall-package opencv-python-headless
```

The same command works in `cli` and `ui`.

## Detection model
A detection model is included. `ExportedDetector` downloads version `v1.1` of [comic-detector](https://huggingface.co/TareHimself/comic-detector) (40 MB) the first time, then uses the downloaded file, also offline.

| To use | Set |
|---|---|
| another version | `revision`, such as `v1.1`. Blank means the newest, so results can change by themselves |
| another published model | `repo`, a Hugging Face repo with a `model.pt2` |
| your own file | `model_path`. Then `repo` and `revision` do nothing |

[ARCHITECTURE.md](ARCHITECTURE.md#model-files) describes the file and how to make one.

## Optional: CUDA PyTorch
If you want CUDA-enabled PyTorch, install the matching CUDA wheel after syncing dependencies.

Example for CUDA 12.8:
```bash
uv pip install --index-url https://download.pytorch.org/whl/cu128 --upgrade torch torchvision
```

If you use another CUDA version, swap `cu128` for the matching index from the PyTorch install matrix.

## Optional: Polyglyph
`PolyglyphDrawer` needs the `polyglyph` extra. It is built from source, so install [Rust](https://rustup.rs) first.

```bash
uv sync --extra polyglyph
```

The same command works in `cli` and `ui`. Without the extra, the drawer is not offered.

It fits the text into the shape of the bubble, and `margin` is the distance to the bubble's edge. `HorizontalDrawer` uses the largest rectangle inside the bubble. A text that does not fit is left out. A letter that no font has is removed (a dash becomes a space). Both give a warning. In code, `draw_texts` returns the result and the removed letters of each text.

Lines of Japanese and Chinese end between words, found by [BudouX](https://github.com/google/budoux). They end between whole phrases if the text keeps 90% of its size, else between words if it keeps 80%, else anywhere the typesetting rules allow. BudouX guesses, so slang can still be cut. In code, the lines of a result have an invisible U+2060 between letters that stay together.

It takes the arguments of `HorizontalDrawer`, but `font_files` instead of `font_file`, and these:

| Argument | Default | Meaning |
|---|---|---|
| `font_files` | | One or more font files with `;` between them. A letter that the first font lacks comes from the next one that has it. In code it is a list |
| `outline_percent` | `5` | Outline width on each side of a letter, in percent of the font size |
| `orientation` | `automatic` | `rows` or `columns`. `automatic` uses columns for Japanese and Chinese in bubbles with a height of at least 85% of the width |
| `direction` | `automatic` | The side where reading starts: `left_to_right` or `right_to_left`. `automatic` follows the language. Columns cannot go from left to right |
| `hyphenate` | `true` | Splits long words by the rules of the target language, or by English rules if it has none. `false` splits no word, so long words make the text smaller |

```yaml
drawer:
  class: PolyglyphDrawer
  args:
    font_files: fonts/comic.ttf; fonts/arial.ttf; fonts/malgun.ttf
```

A value that is not `automatic` applies to every text, whatever its language is.

### Compare it with `HorizontalDrawer`
Run from the project root. It needs a folder of pages, a font and a detection model.

```bash
uv run --locked --project localizer/tests python localizer/scripts/compare_drawers.py --pages <folder> --font <file> --detector <model.pt2>
```

It prints the time per page, the font sizes and the texts not drawn or changed. The report and a side by side picture of each page go to `localizer/.local/drawer-comparison`.
