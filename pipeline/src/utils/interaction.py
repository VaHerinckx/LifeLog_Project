"""
Lets processors know whether someone is at the keyboard.

Jobs started from the control panel have no keyboard. A processor that needs an
answer from the user must then raise NeedsInput instead of calling input().
"""
import os

NONINTERACTIVE_ENV = 'LIFELOG_NONINTERACTIVE'


class NeedsInput(Exception):
    """Processing cannot continue until the user provides something (e.g. a podcast name)."""


class PromptBlocked(BaseException):
    """
    An unexpected input() call in a job without keyboard.
    Derives from BaseException so that the processors' broad `except Exception`
    blocks cannot turn it into a vague failure.
    """


def is_interactive():
    return os.environ.get(NONINTERACTIVE_ENV) != '1'


def block_prompts():
    """Make any input() call in this process fail immediately with a clear message."""
    import builtins

    def blocked_input(prompt=''):
        raise PromptBlocked(f"Unexpected question during processing: {str(prompt).strip()}")

    os.environ[NONINTERACTIVE_ENV] = '1'
    builtins.input = blocked_input
