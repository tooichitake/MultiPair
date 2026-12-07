"""The errors of the report: every one stops the command and carries the way out.

The report never skips a record or an input. A missing or changed file, a record of another
protocol, a profile that no longer matches the protocol record and a macro without a source are
errors with a repair text (``IntegrityError``'s ``Repair:`` line), so a stopped report says what
to run or to restore. They are typed so that a test (and a caller) can tell them apart.
"""

from __future__ import annotations

from pathlib import Path

from ..utils.integrity import IntegrityError


class ReportError(IntegrityError):
    """Base of the report's errors."""


class MissingRecordError(ReportError):
    """A run record the report reads does not exist: the repair names the stage and the command
    that writes it."""

    def __init__(self, path: Path | str, *, stage: str, command: str) -> None:
        self.path, self.stage, self.command = Path(path), stage, command
        super().__init__(
            f"The record {path} of stage {stage} does not exist",
            repair=f"Run the stage that writes it: {command}",
        )


class StageNotCompleteError(ReportError):
    """The receipt of a stage does not say ``complete``: the records beside it are those of an
    earlier attempt or half written, and the report does not read them as final."""

    def __init__(self, path: Path | str, *, stage: str, status: object, command: str) -> None:
        self.path, self.stage, self.status, self.command = Path(path), stage, status, command
        super().__init__(
            f"The receipt {path} of stage {stage} says {status!r}, not 'complete'",
            repair=f"Finish the stage: {command}",
        )


class MissingInputError(ReportError):
    """A file of the inputs folder does not exist."""

    def __init__(self, path: Path | str, *, what: str) -> None:
        self.path = Path(path)
        super().__init__(
            f"The input {path} ({what}) does not exist",
            repair="Write the file into the inputs folder (docs: report/data_dictionary.json)",
        )


class BadInputError(ReportError):
    """An input file or a record does not have the layout the report reads."""

    def __init__(self, path: Path | str, problem: str, *, repair: str) -> None:
        self.path = Path(path)
        super().__init__(f"{path}: {problem}", repair=repair)


class MissingArmError(ReportError):
    """The study lacks a profile, a captioner, an arm or a benchmark an output requires."""

    def __init__(self, output: str, unmet: list[str]) -> None:
        self.output, self.unmet = output, unmet
        super().__init__(
            f"The output {output} requires {'; '.join(unmet)}, which the study does not have",
            repair="Add the missing profile or arm to the protocol record and run it, or leave "
            "the output out of the manifest (a formal report has every output)",
        )


class WrongProtocolError(ReportError):
    """A record was written under another protocol record than the one in force."""

    def __init__(self, path: Path | str, found: str | None, expected: str | None) -> None:
        self.path = Path(path)
        super().__init__(
            f"{path} was written under the protocol record {found}, not the one in force "
            f"({expected})",
            repair="Run the stage again under the protocol record in force "
            "(python -m caption_curation.run ... --resume), or point --protocol at the record "
            "the run was made under",
        )


class ProfileChangedError(ReportError):
    """A profile no longer resolves to what the protocol record says."""

    def __init__(self, profile: str, differing: list[str]) -> None:
        self.profile, self.differing = profile, differing
        super().__init__(
            f"The profile {profile} differs from the protocol record in {differing}",
            repair="Restore the profile to the committed one the record was written from (git "
            "checkout), or write and commit a new record (tools/write_protocol.py)",
        )


class ChangedInputError(ReportError):
    """A file the previous report was built from has changed since."""

    def __init__(self, manifest: Path | str, changed: list[str]) -> None:
        self.manifest, self.changed = Path(manifest), changed
        super().__init__(
            f"{len(changed)} input(s) differ from the report the output directory already holds "
            f"({manifest}): {changed[:5]}",
            repair="Restore the changed input, or move the output directory (or its manifest.json) "
            "away to build the report again from the inputs as they are now",
        )


class MissingPictureError(ReportError):
    """A picture file a figure shows does not exist (the pictures are data, not run records)."""

    def __init__(self, path: Path | str, *, what: str) -> None:
        self.path = Path(path)
        super().__init__(
            f"The picture {path} ({what}) does not exist",
            repair="Restore the picture under data/raw (the pool, the benchmark images or the "
            "render bank the record names); a render bank that lacks the picture is made again "
            "by stage 04 of the arm",
        )


class ChangedFileError(ReportError):
    """A file the report relies on (a picture, the stored predictions of a window) is not the one
    its record names: another SHA-256 than the stage wrote."""

    def __init__(self, path: Path | str, found: str, recorded: str, *, record: str) -> None:
        self.path, self.found, self.recorded = Path(path), found, recorded
        super().__init__(
            f"{path} has the SHA-256 {found}, the record {record} names {recorded}",
            repair="Restore the file the record was written for, or run the stage that wrote "
            "the record again over the file as it is now",
        )


class MismatchedSelectionError(ReportError):
    """The selection analysis measured another render set or order than the main arm used."""

    def __init__(self, field: str, analysis: str | None, main_arm: str | None) -> None:
        self.field = field
        super().__init__(
            f"The selection analysis measured {field} {analysis}, the main arm's stage 04 holds "
            f"{main_arm}",
            repair="Run stage 04 of the arm that renders every caption again over the stage-03 "
            "products the main arm used (python -m caption_curation.run --method "
            "repair_all --stage pairing)",
        )


class MissingStratumError(ReportError):
    """The audit record lacks a paired comparison the report reads."""

    def __init__(self, path: Path | str, key: str, *, rule: str) -> None:
        self.path, self.key = Path(path), key
        super().__init__(
            f"{path} has no paired comparison {key!r}",
            repair=rule,
        )


class MissingFigureDataError(ReportError):
    """A figure of the paper lacks a row of a tidy table it draws (a curve, a window of a fit, the
    chosen window of a seed): the figure is not drawn with a hole in it."""

    def __init__(self, figure: str, table: str, what: str) -> None:
        self.figure, self.table, self.what = figure, table, what
        super().__init__(
            f"The figure {figure} draws {what}, which the table {table} does not hold",
            repair=f"Run the stage that writes the records {table} is built from (see "
            "report/README.md) and build the report again, or leave the figure out of the "
            "manifest (a formal report has every output)",
        )


class MacroError(ReportError):
    """A macro has no source, two macros share a name, or a macro cannot be resolved."""

    def __init__(self, macro: str, problem: str) -> None:
        self.macro = macro
        super().__init__(
            f"Macro {macro}: {problem}",
            repair="Declare the macro with exactly one source in the macro registry "
            "(report/macros_*.py) and name it once",
        )


class MissingCellError(ReportError):
    """A table of the paper has no number for a cell of one of our rows: the record that should
    hold it does not (a missing arm, domain, seed or metric), so the table is not printed with a
    hole in it."""

    def __init__(self, table: str, row: str, column: str, *, where: str) -> None:
        self.table, self.row, self.column = table, row, column
        super().__init__(
            f"The table {table} has no value for the row {row!r} in the column {column!r} "
            f"({where})",
            repair="Train and read the arm of the row on the benchmark of the column (stages 05 "
            "and 06), add it to the profile in the protocol record, or leave the row out of the "
            "table's layout (report/tables_*.py)",
        )
