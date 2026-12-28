import re

from pages import ROOT

from comic_localizer_config import default_registry


def test_the_example_for_an_own_plugin_works():
    readme = (ROOT / "config/README.md").read_text(encoding="utf-8")
    [example] = re.findall(
        r"```python\n(from [^`]*MyDetector.*?)```", readme, re.DOTALL
    )
    names: dict[str, object] = {}
    exec(example, names)
    detector = names["detector"]
    assert (detector.model_path, detector.confidence) == ("model.pt2", 70)


def test_the_documents_explain_the_packages_and_the_registry():
    readme = (ROOT / "config/README.md").read_text(encoding="utf-8")
    for word in (
        "comic_localizer.plugins",
        "registry.add",
        "`Default`",
        "load_pipeline",
    ):
        assert word in readme
    architecture = (ROOT / "localizer/ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "comic_localizer_config/builtin" in architecture
    for document in (
        "README.md",
        "cli/README.md",
        "ui/README.md",
        "localizer/ARCHITECTURE.md",
    ):
        text = (ROOT / document).read_text(encoding="utf-8")
        assert "config/README.md" in text
        for gone in ("get_arguments", "construct_", "BasePlugin", "is_valid"):
            assert gone not in text, document


def test_every_plugin_is_in_the_architecture_document():
    architecture = (ROOT / "localizer/ARCHITECTURE.md").read_text(encoding="utf-8")
    for entry in default_registry().subclasses_of(object):
        assert f"`{entry.name}`" in architecture
