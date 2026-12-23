from comic_localizer.core.constants import DetectionType

type Label = DetectionType | None

TARGETS: dict[str, Label] = {
    "bubble": DetectionType.TextInBubble,
    "free": DetectionType.TextOnPage,
    "ignore": None,
}
KNOWN_NAMES: dict[str, Label] = {
    "text_bubble": DetectionType.TextInBubble,
    "bubble": DetectionType.TextInBubble,
    "text_free": DetectionType.TextOnPage,
    "text": DetectionType.TextOnPage,
}


def map_classes(class_names: dict[int, str], label_mapping: str) -> dict[int, Label]:
    """What each class of a model means. None means that its boxes are ignored."""
    known_classes = f"The model has the classes: {', '.join(class_names.values())}"
    if label_mapping.strip():
        labels = _parse(label_mapping, known_classes)
        extra = labels.keys() - {_key(name) for name in class_names.values()}
        if extra:
            raise ValueError(
                f"Label mapping names classes that do not exist: "
                f"{', '.join(sorted(extra))}. {known_classes}"
            )
    else:
        labels = KNOWN_NAMES

    unmapped = [name for name in class_names.values() if _key(name) not in labels]
    if unmapped:
        raise ValueError(
            f"No label mapping for: {', '.join(unmapped)}. {known_classes}. "
            f'Set it like "{unmapped[0]}=bubble", with one of: {", ".join(TARGETS)}'
        )
    return {index: labels[_key(name)] for index, name in class_names.items()}


def _parse(label_mapping: str, known_classes: str) -> dict[str, Label]:
    labels: dict[str, Label] = {}
    for entry in label_mapping.split(","):
        name, equals, target = (_key(part) for part in entry.rpartition("="))
        if not equals or not name or target not in TARGETS:
            raise ValueError(
                f'Label mapping "{entry.strip()}" is not name=target, with one of '
                f"these targets: {', '.join(TARGETS)}. {known_classes}"
            )
        if name in labels:
            raise ValueError(f'Label mapping has "{name}" twice. {known_classes}')
        labels[name] = TARGETS[target]
    return labels


def _key(name: str) -> str:
    return name.strip().casefold()
