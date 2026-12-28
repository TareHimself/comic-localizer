"""Gradio front-end for the comic-localizer pipeline.

Every plugin in the registry is rendered from its options, so new plugins need no UI
work. Config load / save round-trips the same ``pipeline:`` YAML that ``load_pipeline``
reads.

    uv run python gradio_app.py        (from ui/)
"""

import os
import tempfile

import gradio as gr
import numpy as np
import yaml
from dotenv import load_dotenv

from comic_localizer.pipelines.image_to_image import STAGES, ImageToImagePipeline
from comic_localizer_config import (
    Choice,
    Decimal,
    ConfigError,
    Entry,
    Integer,
    Option,
    Toggle,
    default_registry,
    read_stages,
)

load_dotenv()

CLEAN_STAGES = ["detector", "segmenter", "cleaner"]
TRANSLATE_STAGES = CLEAN_STAGES + ["ocr", "translator", "drawer"]
REGISTRY = default_registry()
# {stage: {name: entry}}
PLUGINS = {
    s: {e.name: e for e in REGISTRY.subclasses_of(STAGES[s])} for s in TRANSLATE_STAGES
}


def _default_config() -> dict:
    out = {}
    for stage, entries in PLUGINS.items():
        entry = next(iter(entries.values()))
        out[stage] = {"class": entry.name, "args": entry.form_values({})}
    return out


def _choices(stage: str):
    return [(entry.label, name) for name, entry in PLUGINS[stage].items()]


def _option_component(option: Option, value):
    shared = {
        "label": option.label,
        "info": option.description or None,
        "interactive": True,
    }
    if isinstance(option, Choice):
        return gr.Dropdown(list(option.choices), value=value, **shared)
    if isinstance(option, Integer):
        return gr.Number(value=value, precision=0, **shared)
    if isinstance(option, Decimal):
        return gr.Number(value=value, **shared)
    if isinstance(option, Toggle):
        return gr.Checkbox(value=bool(value), **shared)
    return gr.Textbox(value=value, **shared)


def _assemble(selected: dict, flat: list[tuple[str, str]], values: tuple) -> dict:
    config = {}
    for (stage, arg_id), value in zip(flat, values):
        config.setdefault(stage, {"class": selected[stage], "args": {}})
        config[stage]["args"][arg_id] = value
    for stage in selected:  # stages with no args
        config.setdefault(stage, {"class": selected[stage], "args": {}})
    return config


async def _run(operation, image, config: dict):
    if image is None:
        raise gr.Error("Upload an image first.")
    stages = CLEAN_STAGES if operation == "Clean" else TRANSLATE_STAGES
    kwargs = {s: REGISTRY.build(config[s]) for s in stages}
    out = await ImageToImagePipeline(**kwargs)([np.ascontiguousarray(image)])
    return (image, out[0])


def _to_yaml(config: dict, operation) -> str:
    stages = CLEAN_STAGES if operation == "Clean" else TRANSLATE_STAGES
    pipeline = {
        s: {"class": config[s]["class"], "args": config[s].get("args") or None}
        for s in stages
    }
    path = os.path.join(tempfile.mkdtemp(), "config.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"pipeline": pipeline}, f, sort_keys=False)
    return path


def _from_yaml(file, config: dict):
    try:
        loaded = {
            stage: _shown_spec(stage, spec)
            for stage, spec in read_stages(file).items()
            if stage in PLUGINS
        }
    except ConfigError as error:
        raise gr.Error(str(error)) from error
    config = {**config, **loaded}
    return [config, *[gr.update(value=config[s]["class"]) for s in PLUGINS]]


def _shown_spec(stage: str, spec: dict) -> dict:
    name = spec["class"]
    if name not in PLUGINS[stage]:
        raise ConfigError(
            f"There is no {stage} named {name}. Use one of: {', '.join(PLUGINS[stage])}"
        )
    values = PLUGINS[stage][name].form_values(spec.get("args") or {})
    return {"class": name, "args": values}


def build() -> gr.Blocks:
    with gr.Blocks(title="comic-localizer") as demo:
        # config holds only what "Load config" restores; live edits are read
        # straight off the rendered components at run / save time.
        config = gr.State(_default_config())

        gr.Markdown("## comic-localizer")
        with gr.Row():
            left = gr.Column(scale=1)
            right = gr.Column(scale=3)

        with right:
            image_in = gr.Image(type="numpy", label="Page", height=460)
            result = gr.ImageSlider(label="Before / after", height=620)

        with left:
            operation = gr.Radio(
                ["Clean", "Translate"], value="Clean", label="Operation"
            )
            dropdowns = {
                s: gr.Dropdown(
                    _choices(s), value=next(iter(PLUGINS[s])), label=s.capitalize()
                )
                for s in PLUGINS
            }

            # Everything below is built inside the render so its event listeners
            # stay valid across re-renders.
            @gr.render(inputs=[*dropdowns.values(), operation, config])
            def _render(*vals):
                *picks, operation_val, cfg = vals
                selected = dict(zip(PLUGINS, picks))
                stages = CLEAN_STAGES if operation_val == "Clean" else TRANSLATE_STAGES

                with gr.Row():
                    run_btn = gr.Button("Run", variant="primary")
                    save_btn = gr.DownloadButton("Save config")
                    load_btn = gr.UploadButton(
                        "Load config", file_types=[".yaml", ".yml"]
                    )

                flat: list[tuple[str, str]] = []
                comps: list = []
                for stage in stages:
                    name = selected[stage]
                    entry: Entry = PLUGINS[stage][name]
                    seed = (
                        cfg[stage]["args"]
                        if cfg[stage]["class"] == name
                        else entry.form_values({})
                    )
                    if not entry.options:
                        continue
                    with gr.Accordion(
                        f"{stage.capitalize()} · {entry.label}", open=True
                    ):
                        for option in entry.options:
                            comps.append(_option_component(option, seed[option.name]))
                            flat.append((stage, option.name))

                async def _do_run(image, op, *values, sel=selected, fl=flat):
                    return await _run(op, image, _assemble(sel, fl, values))

                def _do_save(op, *values, sel=selected, fl=flat):
                    return _to_yaml(_assemble(sel, fl, values), op)

                run_btn.click(_do_run, [image_in, operation, *comps], result)
                save_btn.click(_do_save, [operation, *comps], save_btn)
                load_btn.upload(
                    _from_yaml, [load_btn, config], [config, *dropdowns.values()]
                )

    return demo


if __name__ == "__main__":
    build().launch(
        inbrowser=True, server_port=5000, theme=gr.themes.Soft(), show_error=True
    )
