# Config

Builds [comic-localizer](../localizer/README.md) pipelines from YAML files. The [CLI](../cli/README.md) and the [UI](../ui/README.md) use it.

```python
from comic_localizer_config import default_registry, load_pipeline

pipeline = load_pipeline("config.yaml", default_registry())
```

The file names a class for each stage and its options. A stage that is missing, or has the class `Default`, does nothing. See [example_config.yaml](../cli/example_config.yaml).

```yaml
pipeline:
  detector:
    class: ExportedDetector
    args:
      confidence: 80
```

An option without a default is needed. Unknown options, classes and devices stop the start, and the message says what you can use.

## Add your own plugin

Subclass the interface of a stage from `comic_localizer.core.plugin`, then add the class to a registry with its options:

```python
from comic_localizer.core.plugin import Detector
from comic_localizer_config import Integer, Text, default_registry


class MyDetector(Detector):
    def __init__(self, model_path: str, confidence: int) -> None:
        super().__init__()
        self.model_path = model_path
        self.confidence = confidence


registry = default_registry()
registry.add(
    MyDetector,
    options=[
        Text("model_path", "Model Path"),
        Integer("confidence", "Confidence", default=70),
    ],
)
detector = registry.build({"class": "MyDetector", "args": {"model_path": "model.pt2"}})
```

| Option | Your class gets |
|---|---|
| `Text` | text |
| `Integer` | a whole number |
| `Decimal` | a number, such as `1.2` |
| `Toggle` | `True` or `False` |
| `Choice` | the chosen value. Forms offer `choices`, but a file can name another value, so check it in your class |
| `Language` | a language code. `Japanese` becomes `ja` |
| `Device` | a `torch.device` that this computer has |

- To turn a value into something else, pass `read`, a function that raises `ValueError` when it cannot.
- To build the object in another way, pass `build` to `add`. It gets the options as keyword arguments.
- The name in the file is the class name. Pass `name` to change it. A name can be used only once.

## Use it in the CLI and UI

Put the plugin in a package that announces a function:

```toml
[project.entry-points."comic_localizer.plugins"]
mine = "my_plugins:register"
```

```python
def register(registry):
    registry.add(MyDetector, options=[...])
```

Install the package in the environment of `cli` or `ui`. It then works in files and shows up in the UI (the UI has no menu for color detectors):

```bash
uv pip install ../my-plugins
```

`uv sync` removes packages that `pyproject.toml` does not list, so install it again afterwards.

The code of every installed plugin package runs when the CLI or UI starts. A YAML file cannot name code to load.
