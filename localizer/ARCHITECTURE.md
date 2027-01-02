# Translator Architecture

This document describes the architecture of `localizer/src/comic_localizer`: a
plugin-based pipeline for detecting, cleaning, translating, and
redrawing text in manga/comic images.

## High-level design

The package is built around a small set of **plugin base classes** (one per
pipeline stage). Every concrete implementation (a detector, a DeepL
translator, an OpenCV inpainting cleaner, ...) subclasses one of these bases
and can be swapped in independently. Two top-level **pipelines** wire plugin
instances together:

- `ImageToImagePipeline` — takes a batch of images, returns the same images
  with text detected, cleaned, translated, and redrawn.
- `CbzPipeline` — reads pages out of a `.cbz` (zip) archive, runs them through
  an `ImageToImagePipeline` in batches, and writes a translated `.cbz` back out.

Pipelines are assembled either directly in code (see `src/main.py`) or from a
YAML file with the [config package](#the-two-packages).

## Package layout

```
src/comic_localizer/
├── core/            # Interfaces of the stages, shared types
├── detection/        # Detector plugins (find text bubble/free-text boxes)
├── segmentation/      # Segmenter plugins (precise per-glyph polygons)
├── cleaning/         # Cleaner plugins (remove/inpaint original text)
├── color_detection/    # ColorDetector plugins (pick text/outline color)
├── ocr/             # OCR plugins (extract text from a cropped section)
├── translation/       # Translator plugins (translate OCR text)
├── drawing/          # Drawer plugins (render translated text back into the image)
├── pipelines/        # ImageToImagePipeline and CbzPipeline (orchestration)
├── atlas_packing.py  # Packs crops onto one image
├── generation.py     # Length limit of generated text
├── openai_client.py  # Client that the OpenAI plugins share
└── utils.py          # Shared helpers (color conversion, text layout, language codes, ...)
```

The seven plugin folders (`detection`, `segmentation`, `cleaning`, `color_detection`,
`ocr`, `translation`, `drawing`) hold one file per implementation.

## Core abstractions (`core/plugin.py`)

A plugin subclasses the interface of its stage and takes plain typed arguments. It knows
nothing about YAML, forms or names on screen.

The seven pipeline-stage base classes, each with a default no-op
implementation and an async `__call__` entry point:

| Base class     | `__call__` signature                                                          | Produces |
|-----------------|--------------------------------------------------------------------------------|----------|
| `Detector`      | `(frames) -> list[list[DetectionResult]]`                                       | Bounding boxes for text-bearing regions (`DetectionType.TextInBubble` / `TextOnPage`) |
| `Segmenter`     | `(frames, detections) -> list[list[SegmentationResult]]`                         | One result per detection, in the same order: all `polygons` of the text that belongs to it. Used for the inpainting mask and the OCR image. A wrong number of results is an error |
| `Cleaner`       | `(frames, masks, segments, detections) -> list[np.ndarray]`                       | Frames with the original text removed/inpainted |
| `ColorDetector` | `(text, cleaned, original) -> list[ColorDetectionResult]`                        | Text + outline RGB color to draw with |
| `OCR`           | `(batch of cropped sections) -> list[OcrResult]`                                 | Extracted text + detected language per section |
| `Translator`    | `(batch of OcrResult) -> list[TranslatorResult]`                                 | Translated text + target language per section |
| `Drawer`        | `(polygons, translations, colors, max_font_sizes) -> list[Drawn \| NotDrawn]` | `Drawn`: a picture of the text and its mask. `NotDrawn`: the reason, and the original stays. `max_font_sizes` has the largest size of each text in pixels of the page, from `max_font_size_for_page` |

## The two packages

| Package | Holds |
|---|---|
| `comic-localizer` (this folder) | the interfaces, the pipelines and the plugins |
| [`comic-localizer-config`](../config/README.md) | the registry, the options of each plugin with label, description and default, and reading YAML files |

```mermaid
flowchart LR
    Y["config.yaml"] --> C["comic_localizer_config\nregistry.build(class, args)"]
    O["installed plugin packages"] --> C
    C -- "typed arguments" --> P["ImageToImagePipeline"]
```

`comic-localizer` never imports the config package. To add a plugin here, write the class,
then describe its options in `config/src/comic_localizer_config/builtin`. A test compares
the options with the arguments of the class. Limits on values, such as `confidence` from
1 to 100, belong in the class.

A config file looks like this. `class: Default` leaves a stage out:

```yaml
pipeline:
  detector: {class: ExportedDetector}
  segmenter: {class: TextMaskSegmenter, args: {device: cuda}}
  cleaner: {class: OpenCvCleaner}
  translator: {class: DeepLTranslator, args: {auth_key: "...", language: "en"}}
  ocr: {class: MangaOCR}
  drawer: {class: HorizontalDrawer, args: {font: "font.ttf"}}
  color_detector: {class: Default}
```

## Available plugin implementations

| Category | Implementations |
|---|---|
| Detector | `ExportedDetector` (any model saved with `torch.export`, by default a published one that it downloads). See [Model files](#model-files) |
| Segmenter | `TextMaskSegmenter` (finds single letters inside each detection). See [Text assignment](#text-assignment) |
| Cleaner | `AllWhiteCleaner`, `OpenCvCleaner` (`cv2.inpaint`), `LamaCleaner` (a `PatchedAiCleaner`: a torch-scripted inpainting model, optionally run per-patch instead of on the whole frame). `LamaCleaner` needs no `model_path` -- it pulls its default model from the Hub; `model_path` may be a local file, a `owner/name` repo id, or `owner/name:filename`. |
| ColorDetector | `BasicColorDetector` (black-on-white heuristic), `OpenAiColorDetector` |
| OCR | `DebugOCR`, `ComicOCR` (five languages, by default a published model that it downloads, see [Comic OCR files](#comic-ocr-files)), `MangaOCR`, `HuggingFaceOCR`, `OpenAiOCR`, `MinstralOCR`, `GoogleCloudOCR` |
| Translator | `DebugTranslator`, `PipeTranslator` (passthrough), `CTranslateTranslator`, `DeepLTranslator`, `HuggingFaceTranslator`, `OpenAiTranslator` |
| Drawer | Both find their fonts with `drawing/font_source.py`, which downloads links once. `HorizontalDrawer` (font-fit + wrap text renderer), `PolyglyphDrawer` (fallback fonts, rows or columns, all texts in one Polyglyph call; `drawing/writing.py` chooses direction and word splitting from language, bubble size and settings; `drawing/phrases.py` finds where Japanese and Chinese lines may end; needs the `polyglyph` extra, see the [README](README.md#optional-polyglyph)) |

## Color-space convention

Arrays flowing through the pipeline are **RGB**, end to end (confirmed by
`CbzPipeline.read_image`, which decodes with `cv2.IMREAD_COLOR_RGB`, and
`CbzPipeline.write_image_sync`, which converts RGB→BGR immediately before
`cv2.imwrite`). Any code that hands an image to a BGR-only API (`cv2.imencode`,
`cv2.imwrite`) must convert at that boundary, not before. PIL-facing helpers (`cv2_to_pil`,
`pil_to_cv2`, `ensure_gray` in `utils.py`) assume RGB throughout, since PIL's
own array convention is RGB.

## Model files

`ExportedDetector` runs a `.pt2` file saved with `torch.export`, whatever made
the model:

| Part | Content |
|---|---|
| Input | `uint8`, shape `[pages, 3, size, size]`, RGB. The page is shrunk to fit at the top left, the rest is gray (114). The number of pages must be dynamic |
| Output | shape `[pages, boxes, 4 + classes]`: left, top, right, bottom in pixels of the input, then a score from 0 to 1 for each class |
| `detector.json` in the extra files | `classes`: the class names in the order of the scores. `input_size`: `size` in pixels |

The file is `model_path`, or if that is blank, the `model.pt2` of the Hugging Face
`repo` at the tag, branch or commit `revision`. `detection/model_download.py` holds
the defaults. A blank `revision` means the newest.

The file is checked when the detector loads. Several boxes for one object are
fine: of boxes with the same meaning (bubble or free text) that share more than
45% of their area, only the surest is kept. Boxes below `confidence` (1 to 100 percent, default 70) are
dropped.

To save a model in this form:

```python
import json

import torch

example = torch.zeros((2, 3, 640, 640), dtype=torch.uint8)
program = torch.export.export(
    model, (example,), dynamic_shapes=({0: torch.export.Dim("pages")},)
)
description = {"classes": ["bubble", "text"], "input_size": 640}
torch.export.save(
    program, "model.pt2", extra_files={"detector.json": json.dumps(description)}
)
```

## Detector classes

`ExportedDetector` goes by the class names of the model, in any case and any order:

| Name | Becomes |
|---|---|
| `text_bubble`, `bubble` | `TextInBubble` |
| `text_free`, `text` | `TextOnPage` |

For other names set `label_mapping`, which replaces this table. Every class of
the model needs a target. In code it is a dictionary, such as
`{"speech": DetectionType.TextInBubble, "face": None}`, and `None` ignores the class. In a
config file the targets are `bubble`, `free` and `ignore`:

```yaml
label_mapping: "speech=bubble, sfx=free, face=ignore"
```

A wrong mapping stops the detector when it loads. Free text is skipped unless
`skip_free_text` is off. Then a free text box is still dropped if at least half
of it is inside one bubble box, because the model found the same text twice.

## Comic OCR files

`ComicOCR` runs a `VisionEncoderDecoderModel` of Transformers. Its files come from
`model_path`, or if that is blank, from the Hugging Face `repo` at the tag, branch or
commit `revision`. A model of your own needs the files that `save_pretrained` of the model
and of the tokenizer write:

| File | Has to say |
|---|---|
| `config.json` | `encoder.image_size`: the side of the square picture in pixels. `n_positions` of the decoder: the longest text plus 2, for the start sign and the language. `decoder_start_token_id`, `eos_token_id` and `pad_token_id` |
| `tokenizer.json` | the letters |
| `tokenizer_config.json` | `extra_special_tokens`: a list with one token for each language, such as `<ja>` |
| `model.safetensors` | the weights |

`ocr/comic_picture.py` puts each crop in the middle of the square, on the median color of
its edges. The model gets RGB with the ImageNet mean and spread, and writes the language
first, then the letters. The first token can only be a language.

A model of another kind, a damaged file, and weights or letters that do not belong to the
model stop the OCR when it loads.

## Long pages

A model shrinks every page to its input size, so the bubbles on a long strip get
too small to find. On a double page, each page gets only half of the width.
`detection/pieces.py` solves this for any detector:

```mermaid
flowchart LR
    P["Page"] --> Q{"Strip or\ndouble page?"}
    Q -- No --> W["Detect the whole page"]
    Q -- Yes --> S["split_page"] --> D["Detect the pieces\nin batches"] --> M["merge_pieces"]
```

The short side of a page is shrunk to `page_budget` pixels, 200 by default. If
the long side is then longer than 640, it is cut into pieces of 640 that overlap
by at least 160. With 200, that is every page more than 3.2 times as long as wide.
The page is cut at full size and the model does the shrinking.

A double page is not that long, so it has its own rule. A page that is more than
640 pixels wide and at least 1.2 times as wide as high is cut into two halves.
Each half is 58% of the width, so they share 16% around the fold. A single wide
picture of that shape is cut too.

Set these for `ExportedDetector`:

| Setting | Default | Meaning |
|---|---|---|
| `split_long_pages` | on | Cuts strips and double pages. Off detects every page as a whole |
| `page_budget` | 200 | 1 to 640. A larger value shows larger bubbles to the model and makes more pieces |

A larger budget is not always better. Models that learned from whole pages take
parts of a bubble for bubbles when it looks too large.

`merge_pieces` makes one box per object. A box is cut if it touches an edge of
its piece where the page goes on.

1. A whole box that was found in two pieces keeps the higher confidence.
2. A cut box is dropped if another piece shows the object whole.
3. Halves from neighbouring pieces are joined if they cover nearly the same area
   where the pieces overlap.
4. Any other cut box is dropped if the neighbour covers all of it, because the
   neighbour saw the same place and found nothing. The rest is kept.

Each piece shows an object at most once, and the best match is taken first. Boxes
are never joined only because they overlap, so joined bubbles stay apart.

Another detector passes its own function. It gets a list of images and returns
the results of each one, in pixels of that image:

```python
class OtherDetector(Detector):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        self.pieces = PieceSettings(page_budget=200, piece_length=640)

    async def detect(self, frames: list[np.ndarray]) -> list[list[DetectionResult]]:
        found = detect_in_pieces(frames, self.model, self.pieces)
        return [drop_free_text_in_bubbles(results) for results in found]
```

Anything that compares the boxes of a page, such as `drop_free_text_in_bubbles`,
runs on the merged result.

## Text assignment

`segmentation/assign.py` gives the text that a model found to the detections.
Every segmenter that finds text by itself should use it:

1. Shapes that touch are joined, so text that was found twice counts once.
2. Each piece goes to the box with the nearest center. The distance is relative
   to the size of the box: `max(|dx| / half width, |dy| / half height)`.
3. A piece that reaches into two or more boxes, with less than 90% of it in any
   one of them, is cut where the distances are equal.
4. Text outside every box is left out.

## OCR image

`text_on_flat_color` in `pipelines/ocr_image.py` makes the image that OCR and
color detection read. It depends only on the pixels and masks inside the box:

- The box's own text keeps its pixels. Everything else gets one color.
- The color is the median of the pixels 4 to 6 px outside the text, away from
  other text. This gets past outlines and glow.
- With fewer than 20 such pixels, it is the median of the text mask's edge.
- A box without text of its own gets the median color of the box, without other
  text. If other text covers the whole box, it is white.

`TextMaskSegmenter` masks follow the letters and suit this best.

## The two pipelines

### `ImageToImagePipeline` (`pipelines/image_to_image.py`)

Constructed from one instance of each plugin base class (defaults to the
no-op base classes if not supplied). A plugin of the wrong stage is refused. Its `__call__(batch: list[np.ndarray])`
is the entire per-image translation flow — see the flowchart below. Two
internal dataclasses carry state through the pipeline:

- `TranslatableFrame` — a frame that had at least one detection, plus its
  detections and (once computed) segments.
- `FrameSection` — one detected region within a frame: the raw crop, the
  cleaned crop, the crop fed to OCR that shows only the text of this detection
  (`text`), the mask of that text, and the `polygon` its text may fill with
  `draw_bbox`, its place on the page. The polygon is the outline of the bubble
  (via `find_bubble_polygon`), or the whole detection box for free text. A drawer gets only the polygon, moved so
  that its smallest x and y are 0, and returns a picture and a mask of the
  polygon's size. A drawer that needs a rectangle calls
  `largest_rectangle_inside`. Before drawing, `cut_shared_areas` cuts the area
  that two polygons of a page share down its middle, so joined bubbles do not
  get text on top of each other. The same goes for the box of a free text that
  covers part of another text. A polygon inside another one stays whole.

### `CbzPipeline` (`pipelines/cbz.py`)

Extracts a `.cbz` archive to a temp directory (validating member paths against
zip-slip and naturally sorting page filenames), reads pages in batches of
`batch_size`, runs each batch through an `ImageToImagePipeline`, and writes the
results back out to `output_path`, preserving the archive's folder structure.

## Image processing flow

For a single image with at least one detection, `ImageToImagePipeline.__call__`
does the following (frames with zero detections skip straight through
unchanged):

```mermaid
flowchart TD
    A["Input batch (RGB images)"] --> B["Detector.detect(frames)"]
    B --> C{"Any detections\nin this frame?"}
    C -- No --> PASS["Frame passes through unchanged"]
    C -- Yes --> D["Segmenter.segment(frames, detections)\n(text polygons per detection)"]
    D --> E["make_mask(frame, segments)\nfillPoly -> binary inpaint mask"]
    E --> F["Cleaner.clean(frames, masks, segments, detections)\n(inpaint / whiteout the masked text)"]
    F --> G["clean_frames_using_masks_and_detections\ncomposite cleaned pixels only inside\nmask ∩ detection boxes"]
    G --> H{"OCR plugin is the\nno-op default class?"}
    H -- Yes --> CLEANONLY["Return cleaned frame\n(clean-only mode, no translation)"]
    H -- No --> I["extract_detected_sections_batched\nper detection: raw crop, cleaned crop,\nmask and OCR image of its own text, polygon"]
    I --> J["OCR(section.text for each section)"]
    J --> K{"OCR text\nnon-empty?"}
    K -- No --> DROP["Drop section\n(the original stays)"]
    K -- Yes --> L["Translator(ocr_results)"]
    L --> M{"Translation\nnon-empty?"}
    M -- No --> DROP
    M -- Yes --> N["ColorDetector(text, cleaned_section, section)\n-> text + outline color"]
    N --> N2["keep_polygons_apart_batched\nper page: cut the area that two\npolygons share down its middle"]
    N2 --> O["Drawer.draw(polygon, translation, color,\nlargest font size for the page)"]
    O --> Q{"Drawn?"}
    Q -- "NotDrawn(reason)" --> WARN["Log a warning\n(the original stays)"]
    Q -- "Drawn(picture, mask)" --> P["composite_drawn_sections:\n1) paste cleaned_section into section\n2) alpha-blend drawn text over draw_bbox\n   using its mask"]
    P --> OUT["Final translated frame"]

    PASS --> RESULT["Output batch"]
    CLEANONLY --> RESULT
    DROP --> RESULT
    WARN --> RESULT
    OUT --> RESULT
```

Notes on the diagram:

- The **mask** built in `make_mask` comes from segmentation polygons (tight,
  per-glyph), while the **detection boxes** from the detector are coarser
  (whole speech bubble / text block). Cleaning is deliberately restricted to
  `mask ∩ detection box` (`clean_frame_using_masks_and_detections`) so that
  cleaning never bleeds outside a detected region even if a segment polygon
  extends past it.
- Sections whose OCR result or translation is empty are filtered out before
  color detection/drawing (`valid_ocr_indices` / `valid_translation_indices`)
  — the corresponding image region keeps its cleaned (but undrawn) content.
- The final composite in `composite_drawn_sections` is two steps: first the
  cleaned crop overwrites the original text in-place, then the drawn text is
  alpha-blended on top using the drawer's own mask, so anti-aliased text edges
  blend into the cleaned background instead of leaving hard edges.

## Testing

Unit/integration tests live in `localizer/tests/src/`, one file roughly per
module (e.g. `test_cbz_pipeline.py`, `test_patched_ai_cleaner.py`,
`test_components.py` for OCR/translation/cleaning/drawing plugin behavior).
Run them with `pytest` from `localizer/tests/` (a separate `uv`-managed venv
from the main `localizer/` package). `config/tests/` covers the registry, config files,
plugin packages and the UI, and uses the same venv.

## Checks

The root `.charter/config.json` lists the parts of the repository: `localizer`,
`config`, `cli` and `ui`. Each part has its own `.charter/config.json` with its
checks. Run them from the folder of the part. GitHub runs the same commands for
every part on each pull request.

Failures from before the checks existed are recorded, so only new ones fail.
Each record is in the folder of its part:

| Check | Record | After you fix an old failure |
|---|---|---|
| types | `.basedpyright/baseline.json` | Run the types command without `--baselinemode=lock` |
| lint, size | `ruff.toml` | Remove the rule or file from the list |
| unused | `vulture.toml`, `[tool.deptry]` in `pyproject.toml` | Remove the name from the list |

The root `ruff.toml` holds the lint rules that all parts share.

The folder map of `localizer` is in `localizer/.charter/config.json` and in
`localizer/.importlinter`. Change both.
