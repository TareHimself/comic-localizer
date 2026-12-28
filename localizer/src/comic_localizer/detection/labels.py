from collections.abc import Mapping

from comic_localizer.core.constants import DetectionType

type Label = DetectionType | None
"""None means that the boxes of a class are ignored"""

KNOWN_NAMES: dict[str, Label] = {
    "text_bubble": DetectionType.TextInBubble,
    "bubble": DetectionType.TextInBubble,
    "text_free": DetectionType.TextOnPage,
    "text": DetectionType.TextOnPage,
}


def map_classes(
    class_names: dict[int, str], label_mapping: Mapping[str, Label] | None
) -> dict[int, Label]:
    """What each class of a model means. Without a mapping, the names have to be known."""
    known_classes = f"The model has the classes: {', '.join(class_names.values())}"
    if label_mapping:
        labels = {_key(name): label for name, label in label_mapping.items()}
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
            f'In a config file it looks like "{unmapped[0]}=bubble"'
        )
    return {index: labels[_key(name)] for index, name in class_names.items()}


def _key(name: str) -> str:
    return name.strip().casefold()
