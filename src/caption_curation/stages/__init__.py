"""One thin module per stage (what is run, in which directory, with which receipt); the runner
and the notebooks call the same functions. Larger stages keep their building blocks and the
tables their notebook shows in sibling modules (``pairing_build``, ``pairing_tables``,
``evaluation_scoring``); ``layout`` names the directories, ``renders``
and ``data_metrics`` hold wiring shared by stages 02 to 04."""
