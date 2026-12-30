# Comic Localizer

## What
Extensible comic localizer

## Install
- This repo uses [uv](https://github.com/astral-sh/uv) for package management, see individual parts below for specifics
  
## Parts
- [Actual Translator](./localizer/README.md)
- [Config](./config/README.md) from YAML files, and how to add your own plugins
- A [UI](./ui/README.md) for translating individual images
- A basic [CLI](./cli/README.md) example
  
## Limitations
- Currently no form of text color detection so text will always be black
- Only horizontal left to right text layout is supported for output
- Aside from the detection, text mask and comic OCR models, all models are general-purpose and may or may not work well on manga

## Models Included
- [Detection](https://huggingface.co/TareHimself/comic-detector) of bubbles and text. You can also [use another version or your own](./localizer/README.md#detection-model)
- [OCR](https://huggingface.co/TareHimself/comic-ocr) for Japanese, English, Spanish, Korean and Chinese comics. You can also [use another version or your own](./localizer/README.md#comic-ocr)
- Text mask segmentation
- deepfillv2 inpainting
- lama inpainting

## License
[Apache License 2.0](./LICENSE). Two things have their own terms:

- `fonts/LXGWMarkerGothic-Regular.ttf` has the [Open Font License](./fonts/LXGWMarkerGothic-OFL.txt).
- Models have the license of whoever made them. The official deepfillv2 weights do not allow commercial use.

<!--
Links are currently down, and I'm not sure when I will be able to bring them back up
## Datasets

### Detection

<a href="https://universe.roboflow.com/tarehimself/manga-translator-detection">
    <img src="https://app.roboflow.com/images/download-dataset-badge.svg"></img>
</a>

### Segmentation

<a href="https://universe.roboflow.com/tarehimself/manga-translator-segmentation">
    <img src="https://app.roboflow.com/images/download-dataset-badge.svg"></img>
</a>
-->
<!-- 
## Glossary

- Bubble: a speech bubble
- Free text: text found on pages but not in speech bubbles
- Bubble Text: text within speech bubbles -->
