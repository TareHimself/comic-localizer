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
- No detection model is included. [Model files](./localizer/ARCHITECTURE.md#model-files) describes what the detector needs
- Currently no form of text color detection so text will always be black
- Only horizontal left to right text layout is supported for output
- Aside from the text mask model, all models are general-purpose and may or may not work well on manga

## Models Included
- Text mask segmentation
- deepfillv2 inpainting
- lama inpainting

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
