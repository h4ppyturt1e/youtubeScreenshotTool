"""Exceptions shared by the pipeline, the CLI and the GUI."""


class TabStitchError(Exception):
    """An expected failure with a message fit to show the user."""


class Cancelled(TabStitchError):
    """The user stopped the job."""

    def __init__(self) -> None:
        super().__init__("Cancelled.")
