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

## Comic OCR
`ComicOCR` reads Japanese, English, Spanish, Korean and Chinese, and tells the translator which language each text has. It downloads version `v1` of [comic-ocr](https://huggingface.co/TareHimself/comic-ocr) (140 MB) the first time, then uses the downloaded files, also offline.

```yaml
ocr:
  class: ComicOCR
  args:
    device: cuda
```

| To use | Set |
|---|---|
| another version | `revision`, such as `v1`. Blank means the newest, so results can change by themselves |
| another published model | `repo`, a Hugging Face repo with the same files |
| your own files | `model_path`, a folder. Then `repo` and `revision` do nothing |

A text can have up to 200 letters. The end of a longer one is missing.

[ARCHITECTURE.md](ARCHITECTURE.md#comic-ocr-files) describes the files.

## Fonts
A drawer needs a font: `font` of `HorizontalDrawer`, or `fonts` of `PolyglyphDrawer`. Both take a file or a link. A link is downloaded the first time, then also works offline. [FONTS.md](../fonts/FONTS.md) lists free fonts with links to copy.

## Optional: CUDA PyTorch
If you want CUDA-enabled PyTorch, install the matching CUDA wheel after syncing dependencies.

Example for CUDA 12.8:
```bash
uv pip install --index-url https://download.pytorch.org/whl/cu128 --upgrade torch torchvision
```

If you use another CUDA version, swap `cu128` for the matching index from the PyTorch install matrix.

## Text size
Both drawers use the largest font size that fits the bubble, up to a limit that follows the page. The limit is 30 pixels on a page that is 1600 pixels high, 60 pixels at 3200, and so on. A page counts as at most 1.6 times as high as it is wide, so long strips do not get huge text.

| Argument | Default | Meaning |
|---|---|---|
| `font_scale` | `1` | Multiplies the limit. `1.2` makes the largest text 20% larger. More than 0 |
| `min_font_size_percent` | `17` | The smallest font size, in percent of the largest one |
| `line_spacing_percent` | `7` | Space between lines, in percent of the largest font size |
| `margin_percent` | `10` | Space around the text, in percent of the largest font size |

A text that does not fit is not drawn. The original stays on the page, and a warning gives the reason.

## Optional: Polyglyph
`PolyglyphDrawer` needs the `polyglyph` extra. It is built from source, so install [Rust](https://rustup.rs) first.

```bash
uv sync --extra polyglyph
```

The same command works in `cli` and `ui`. Without the extra, the drawer is not offered.

It fits the text into the shape of the bubble. `HorizontalDrawer` uses the largest rectangle inside the bubble. A letter that no font has is removed (a dash becomes a space), with a warning. In code, `draw_texts` returns the result and the removed letters of each text.

Lines of Japanese and Chinese end between words, found by [BudouX](https://github.com/google/budoux). They end between whole phrases if the text keeps 90% of its size, else between words if it keeps 80%, else anywhere the typesetting rules allow. BudouX guesses, so slang can still be cut. In code, the lines of a result have an invisible U+2060 between letters that stay together.

It takes the arguments of `HorizontalDrawer`, but `fonts` instead of `font`, and these:

| Argument | Default | Meaning |
|---|---|---|
| `fonts` | | One or more font files, or [links to them](../fonts/FONTS.md), with `;` between them. A letter that the first font lacks comes from the next one that has it. In code it is a list |
| `outline_percent` | `5` | Outline width on each side of a letter, in percent of the font size |
| `orientation` | `automatic` | `rows` or `columns`. `automatic` uses columns for Japanese and Chinese in bubbles with a height of at least 85% of the width |
| `direction` | `automatic` | The side where reading starts: `left_to_right` or `right_to_left`. `automatic` follows the language. Columns cannot go from left to right |
| `hyphenate` | `true` | Splits long words by the rules of the target language, or by English rules if it has none. `false` splits no word, so long words make the text smaller |

```yaml
drawer:
  class: PolyglyphDrawer
  args:
    fonts: https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/comicrelief/ComicRelief-Bold.ttf; fonts/malgun.ttf
```

A value that is not `automatic` applies to every text, whatever its language is.

### Compare it with `HorizontalDrawer`
Run from the project root. It needs a folder of pages, a font and a detection model.

```bash
uv run --locked --project localizer/tests python localizer/scripts/compare_drawers.py --pages <folder> --font <file> --detector <model.pt2>
```

It prints the time per page, the font sizes and the texts not drawn or changed. The report and a side by side picture of each page go to `localizer/.local/drawer-comparison`.
