"""Downloads published detection models from Hugging Face."""

from pathlib import Path

from comic_localizer.detection.model_file import ModelFileError
from huggingface_hub import (
    constants,
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]
)
from huggingface_hub.errors import (
    EntryNotFoundError,
    HFValidationError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

PUBLISHED_REPO = "TareHimself/comic-detector"
PUBLISHED_REVISION = "v1.1"
MODEL_FILE = "model.pt2"


def download_model(repo: str, revision: str) -> Path:
    """The file in the Hugging Face cache. A blank revision means the newest."""
    revision = revision.strip()
    try:
        return Path(hf_hub_download(repo, MODEL_FILE, revision=revision or None))
    except Exception as error:
        version = f"version {revision}" if revision else "the newest version"
        raise ModelFileError(
            f'The detection model could not be downloaded from "{repo}", {version}: '
            f"{_reason(error)}. To use a file of your own, set model_path"
        ) from error


def _reason(error: Exception) -> str:
    match error:
        case RepositoryNotFoundError():
            return "there is no such repo on Hugging Face, or you may not read it"
        case RevisionNotFoundError():
            return "the repo has no such version"
        case LocalEntryNotFoundError() if constants.HF_HUB_OFFLINE:
            return "HF_HUB_OFFLINE is set, and it was not downloaded before"
        case EntryNotFoundError() if not isinstance(error, LocalEntryNotFoundError):
            return f"that version has no {MODEL_FILE}"
        case HFValidationError():
            return str(error)
        case _:
            cause = str(error.__cause__ or error).partition("\n")[0].rstrip(".")
            return f"Hugging Face did not deliver it ({cause})"
