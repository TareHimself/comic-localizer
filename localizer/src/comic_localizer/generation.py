def length_limit(model_max_length: int | None) -> dict[str, int]:
    """At most 256 new tokens, unless the model brings its own maximum length."""
    return {"max_new_tokens": 256} if model_max_length is None else {}
