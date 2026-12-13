import openai


def friendly_error(error):
    """
    Turn an exception from answering a question into a short message a user
    can act on. The full error is still printed to the server log by the caller.
    """
    if isinstance(error, openai.RateLimitError):
        return "The service is busy right now. Please wait a minute and try again."
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        return "The answer took too long or the connection dropped. Please try again."
    if isinstance(error, openai.AuthenticationError):
        return "The service is not configured correctly. Please contact the site owner."
    if isinstance(error, openai.APIStatusError) and error.status_code >= 500:
        return "The AI service is having problems right now. Please try again shortly."
    return "Something went wrong while answering. Please try again."
