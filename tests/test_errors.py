import httpx
import openai

from utils.errors import friendly_error

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def status_error(cls, code):
    return cls("x", response=httpx.Response(code, request=REQUEST), body=None)


def test_rate_limit():
    assert "busy" in friendly_error(status_error(openai.RateLimitError, 429))


def test_timeout_and_connection():
    assert "too long" in friendly_error(openai.APITimeoutError(request=REQUEST))
    assert "too long" in friendly_error(openai.APIConnectionError(request=REQUEST))


def test_bad_api_key():
    assert "not configured" in friendly_error(status_error(openai.AuthenticationError, 401))


def test_server_error():
    assert "having problems" in friendly_error(status_error(openai.InternalServerError, 503))


def test_anything_else_gets_a_generic_message():
    message = friendly_error(ValueError("secret internal detail"))
    assert "try again" in message
    assert "secret" not in message  # internal details never reach the user
