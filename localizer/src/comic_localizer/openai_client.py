import openai


def openai_client(api_key: str, used_by: str) -> openai.Client:
    if api_key:
        return openai.Client(api_key=api_key)
    raise ValueError(f"{used_by} needs an OpenAI API key")
