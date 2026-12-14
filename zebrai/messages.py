"""Keep CLI, API and diagnostic text in English. Localize at the Tk boundary."""


class Message(str):
    """A normal English string that can carry a translation through worker queues."""

    def __new__(cls, english, chinese):
        value = super().__new__(cls, english)
        value.chinese = chinese
        return value

    def __getnewargs__(self):
        return str(self), self.chinese


def display_text(value, zh):
    """Preserve native error messages, including file names and OS error codes."""
    if isinstance(value, Exception) and len(value.args) == 1 and isinstance(value.args[0], Message):
        value = value.args[0]
    return value.chinese if zh and isinstance(value, Message) else str(value)
