# Localizer

This is the actual localizer, a usage example can be seen in [here](src/main.py)(but it likely wont work due to missing secrets) or in the [CLI](../cli/README.md)

## Install
```bash
uv sync
```

This default install is CPU-compatible.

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

It fits the text into the shape of the bubble, and `margin` is the distance to the bubble's edge. `HorizontalDrawer` uses the largest rectangle inside the bubble. The arguments are the same, plus `outline_percent`. A text that does not fit is left out. A letter the font does not have is removed (a dash becomes a space). Both give a warning. In code, `draw_texts` returns the result and the removed letters of each text.

### Compare it with `HorizontalDrawer`
Run from the project root. It needs a folder of pages, a font and the YOLO models.

```bash
uv run --locked --project localizer/tests python localizer/scripts/compare_drawers.py --pages <folder> --font <file> --detector <model> --segmenter <model>
```

It prints the time per page, the font sizes and the texts not drawn or changed. The report and a side by side picture of each page go to `localizer/.local/drawer-comparison`.
