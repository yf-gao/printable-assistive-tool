"""The results area: progress of a run, the results table with its expanding rows, the ghost choice, the downloads.

``ResultsPanel.render`` draws a ``RunState``: while a run is going, a
progress bar, how many poses are done out of how many, the elapsed time and
a Cancel button; then the table (``state.table_rows``: every number from
``report.result_cells``, sortable by any column, failed rows last; a
row opens to its six pose numbers, with "use this pose", and its tested
points), the
caveat and counts under it, the choice of a second pose to draw as a ghost,
"Export reference file" (only for a watched feasible pose), "Generate
holder" and "Download holder files" (only for a built holder of the watched
pose), with the holder's outcome lines under them, and "Save report". What
the user does is passed back to the page through the
callbacks; nothing here starts or stops a run itself.

A video run (``RunState.video`` set) is drawn with ``VIDEO_COLUMNS`` and
``video_table_rows``, in the order its run gave (not sortable); its opened
row lists the row's ``lines`` (the reason, both movements' numbers, the
change and the warnings) under the pose's numbers, and has no tested
points. A video search's progress is its steps in words (before its first
step, ``SEARCHING_VIDEO``). A video run has no
ghost and no reference file: neither is shown for it. A video run's holder
says one line more under the buttons (``shown_holder_lines``): the pose's
status and reason, as the command line's holder prints them. What was weak in
the tracking is in the results' notes, once, and not repeated there.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from nicegui import events, ui

from easybite.gui.state import HolderState, RunState, can_generate, holder_lines, is_playable, table_rows
from easybite.gui.video import VIDEO_COLUMNS, video_table_rows
from easybite.report import COLUMNS
from easybite.video.report import STATUS_WORDS

CANCEL = "Cancel"
EXPORT = "Export reference file"
SAVE = "Save report"
GENERATE = "Generate holder"
GENERATING = "Generating the holder…"
DOWNLOAD_HOLDER = "Download holder files"
HIT_CLASSES = "text-orange-10 font-bold"      # a replay hit: legible dark orange, unlike the error colour
GHOST = "show second pose as ghost"
PLACEHOLDER = "Score this pose or search for the best poses; the results appear here."
SCORING = "Scoring this pose at every tested point"
SCORING_VIDEO = "Scoring this pose along the tracked movement"
SEARCHING_VIDEO = "Searching along the tracked movement"
_DEFAULT_SORT = "sort_order"

_HEADER = r"""
<q-tr :props="props">
  <q-th auto-width class="text-left">watch</q-th>
  <q-th v-for="col in props.cols" :key="col.name" :props="props">{{ col.label }}</q-th>
</q-tr>
"""
# Each row: a watch button (disabled for a row with nothing to play), the cells, and a button that opens the
# tested points below it. A click on a row's cells watches it, as the watch button does (spec 5.13). The opened
# part gives the pose's six numbers with "use this pose", which copies them into the POSE fields, then the
# tested points; a click on a point watches that point. A video row lists its lines there instead, one per line.
_BODY = r"""
<q-tr :props="props" :class="props.selected ? 'bg-blue-1' : ''">
  <q-td auto-width>
    <q-radio dense size="sm" :model-value="props.selected" :val="true" :disable="!props.row.playable"
             @update:model-value="() => $parent.$emit('watch', props.row.label)" />
    <q-btn flat round dense size="sm" :icon="props.expand ? 'expand_less' : 'expand_more'"
           @click="props.expand = !props.expand" />
  </q-td>
  <q-td v-for="col in props.cols" :key="col.name" :props="props" style="white-space: normal"
        :class="props.row.playable ? 'cursor-pointer' : ''"
        @click="props.row.playable && $parent.$emit('watch', props.row.label)">{{ col.value }}</q-td>
</q-tr>
<q-tr v-show="props.expand" :props="props">
  <q-td colspan="100%" class="bg-grey-1">
    <div class="row items-center no-wrap q-gutter-sm text-xs">
      <span>Pose (palm frame): {{ props.row.pose_words }}</span>
      <q-btn outline dense no-caps size="sm" label="use this pose" style="white-space: nowrap; flex: none"
             @click="$parent.$emit('use', props.row.label)" />
    </div>
    <div v-for="(line, i) in props.row.lines" :key="i" class="text-xs">{{ line }}</div>
    <table v-if="!props.row.lines" class="text-xs">
      <tr><th class="text-left pr-3" v-for="col in props.cols" :key="col.name">
        {{ col.name === 'pose' ? 'tested point' : col.label }}</th></tr>
      <tr v-for="p in props.row.points" :key="p.index" class="cursor-pointer"
          @click="$parent.$emit('point', {label: props.row.label, index: p.index})">
        <td class="pr-3" v-for="col in props.cols" :key="col.name">{{ p[col.name] }}</td>
      </tr>
    </table>
  </q-td>
</q-tr>
"""


class ResultsTable(ui.table):
    """The results table. What it shows (headings and cells) is also what NiceGUI's content filters read."""

    def _displayed_contents(self, *, only_visible: bool) -> list:
        fields = [column["field"] for column in self.columns]
        return [*super()._displayed_contents(only_visible=only_visible),
                *(column["label"] for column in self.columns),
                *(row.get(name) for row in self.rows for name in [*fields, "pose_words"]),
                *(line for row in self.rows for line in row.get("lines", ()))]


def _columns(video: bool) -> list[dict]:
    """The table's columns: the terminal table's (not sortable) for a video run, else the report's (sortable)."""
    return [{"name": key, "label": heading, "field": key, "sortable": not video, "align": "left"}
            for key, heading in (VIDEO_COLUMNS if video else COLUMNS)]


def shown_holder_lines(hs: HolderState) -> list[str]:
    """The lines under the buttons for ``hs``: ``holder_lines``, then, for a video run's holder, its pose's status.

    A video run's holder (``hs.notes`` set) is followed by the pose's status
    and reason, as ``easybite holder --track`` prints them ("Status: …").
    What was weak in the tracking is not repeated: the results' notes show it
    for the run the holder belongs to (the holder's files keep it). A level 1
    holder's lines are ``holder_lines`` alone.
    """
    lines = holder_lines(hs)
    notes = hs.notes
    if hs.holder is None or notes is None:
        return lines
    status = STATUS_WORDS.get(notes["status"], notes["status"])
    return [*lines, f"Status: {status}. {notes['reason']}"]


def elapsed_words(seconds: float) -> str:
    """``seconds`` as hours, minutes and seconds: ``1:02:03``."""
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


class ResultsPanel:
    """The results area of one page."""

    def __init__(self, *, on_watch: Callable[[str], None], on_point: Callable[[str, int], None],
                 on_cancel: Callable[[], None], on_ghost: Callable[[str | None], None],
                 on_export: Callable[[], object], on_save: Callable[[], object],
                 on_use: Callable[[str], None] = lambda label: None,
                 on_generate: Callable[[], object] = lambda: None,
                 on_download_holder: Callable[[], object] = lambda: None) -> None:
        self._on_watch, self._on_point, self._on_ghost = on_watch, on_point, on_ghost
        self.sort_key, self.descending = _DEFAULT_SORT, False
        self._rows: list = []
        self._watching: str | None = None
        self._ghost: str | None = None
        with ui.row().classes("w-full items-center no-wrap gap-2") as self.running:
            self.progress = ui.linear_progress(value=0.0, show_value=False).classes("grow")
            self.progress_text = ui.label().classes("text-sm text-grey-8 whitespace-nowrap")
            self.cancel_button = ui.button(CANCEL, on_click=on_cancel).props("flat dense no-caps")
        self.message = ui.label().classes("text-sm text-negative")
        self.placeholder = ui.label(PLACEHOLDER).classes("text-grey-7")
        columns = _columns(video=False)
        # rowsNumber puts the table in server mode: a click on a heading asks for the sort ("request"), and the rows
        # are sorted here by table_rows, so failed rows stay last and numbers sort as numbers.
        self.table = ResultsTable(rows=[], columns=columns, row_key="label", selection="single",
                                  pagination={"rowsPerPage": 0, "sortBy": _DEFAULT_SORT, "descending": False,
                                              "rowsNumber": 0}, pagination_controls=False) \
            .props("flat dense wrap-cells hide-selected-banner").classes("w-full")
        self.table.add_slot("header", _HEADER)
        self.table.add_slot("body", _BODY)
        self.table.on("request", self._sort_requested)
        self.table.on("watch", lambda e: self._on_watch(str(e.args)))
        self.table.on("point", lambda e: self._on_point(str(e.args["label"]), int(e.args["index"])))
        self.table.on("use", lambda e: on_use(str(e.args)))
        self.notes = ui.label().classes("text-sm text-grey-8")
        self.caveat = ui.label().classes("text-sm")
        self.counts = ui.label().classes("text-sm text-grey-8")
        with ui.row().classes("w-full items-center gap-2") as self.actions:
            self.ghost_box = ui.checkbox(GHOST, on_change=self._ghost_changed).props("dense")
            self.ghost_menu = ui.select([], on_change=self._ghost_changed).props("dense").classes("w-40")
            ui.space()
            self.export_button = ui.button(EXPORT, on_click=on_export).props("outline no-caps")
            self.generate_button = ui.button(GENERATE, on_click=on_generate).props("outline no-caps")
            self.download_holder_button = ui.button(DOWNLOAD_HOLDER, on_click=on_download_holder) \
                .props("outline no-caps")
            self.save_button = ui.button(SAVE, on_click=on_save).props("outline no-caps")
        self.holder_box = ui.column().classes("w-full gap-0")      # the holder's outcome lines
        self._run = RunState()
        self._hs = HolderState()
        self._quiet = False

    # --- what the user does -------------------------------------------------------------------------

    def _sort_requested(self, e: events.GenericEventArguments) -> None:
        if self._run.video is not None:
            return                              # a video run keeps its run's order
        pagination = e.args.get("pagination", {}) if isinstance(e.args, dict) else {}
        self.sort_key = pagination.get("sortBy") or _DEFAULT_SORT
        self.descending = bool(pagination.get("descending")) and pagination.get("sortBy") is not None
        self._show_rows()

    def _ghost_changed(self) -> None:
        if self._quiet:
            return
        if self.ghost_box.value and self.ghost_menu.value is None and self.ghost_menu.options:
            self._quiet = True
            try:
                self.ghost_menu.value = self.ghost_menu.options[0]      # ticked first: the first other pose
            finally:
                self._quiet = False
        self._on_ghost(self.ghost_menu.value if self.ghost_box.value else None)

    # --- drawing a run ------------------------------------------------------------------------------

    def show_message(self, text: str) -> None:
        self.message.set_text(text)
        self.message.set_visibility(bool(text))

    def tick(self, run: RunState, now: float | None = None) -> None:
        """Bring the progress line up to date: poses done, out of how many, and the time since the start."""
        self.running.set_visibility(run.running)
        if not run.running:
            return
        done, total = run.progress
        elapsed = elapsed_words((time.monotonic() if now is None else now) - (run.started_at or 0.0))
        if run.kind == "search":
            self.progress.props(remove="indeterminate")
            self.progress.value = done / total if total else 0.0
            if run.video is None:
                counted = f"Scored {done} of {total} poses"
            elif total:
                counted = f"Step {done} of {total}: {run.progress_words}"
            else:
                counted = SEARCHING_VIDEO               # no step has been reported yet
            self.progress_text.set_text(f"{counted} · {elapsed} elapsed")
        else:
            self.progress.props("indeterminate")
            self.progress_text.set_text(f"{SCORING_VIDEO if run.video is not None else SCORING} · {elapsed} elapsed")
        self.cancel_button.set_visibility(run.kind == "search")

    def render(self, run: RunState, notes: list[str], hs: HolderState | None = None, *,
               watching: str | None = None, ghost: str | None = None, _use_page_view: bool = False) -> None:
        """Draw ``run``: its progress, rows, caveat, counts, ghost choice and which downloads are offered.

        ``hs`` is what the page holds of the holder generated for the watched pose. When ``_use_page_view`` is True,
        ``watching`` and ``ghost`` come from the page rather than ``run``.
        """
        self._run, self._hs = run, hs if hs is not None else HolderState()
        self._watching = watching if _use_page_view else run.watching
        self._ghost = ghost if _use_page_view else run.ghost
        self.tick(run)
        self.show_message(run.message)
        self._rows = list(run.rows)
        self.placeholder.set_visibility(not run.rows and not run.running)
        self.table.set_visibility(bool(run.rows))
        self.table.columns = _columns(run.video is not None)
        self._show_rows()
        self.table.selected = [row for row in self.table.rows if row["label"] == self._watching]
        self.table.update()
        self.notes.set_text(" ".join(notes))
        self.notes.set_visibility(bool(notes) and bool(run.rows))
        self.caveat.set_text(run.caveat)
        self.caveat.set_visibility(bool(run.caveat))
        counts = (run.extra or {}).get("counts")
        checks = (run.extra or {}).get("pose_error_check_words") or {}
        words = []
        if counts:
            words.append("Tried poses by status: " + ", ".join(f"{n} {status}" for status, n in counts.items()) + ".")
        if checks:
            words.append("Pose-error checks: " + "; ".join(f"{label} {check}" for label, check in checks.items()) + ".")
        self.counts.set_text(" ".join(words))
        self.counts.set_visibility(bool(words))
        self._render_actions(run)

    def show_holder(self, hs: HolderState) -> None:
        """Draw ``hs`` (the holder generation has just started, ended or been cleared) with the run drawn last."""
        self._hs = hs
        self._render_actions(self._run)

    def _show_rows(self) -> None:
        video = self._run.video is not None
        rows = video_table_rows(self._rows) if video else table_rows(self._rows, self.sort_key, self.descending)
        selected = {row["label"] for row in self.table.selected}
        self.table.rows = rows
        self.table.selected = [row for row in rows if row["label"] in selected]
        self.table.pagination = {"rowsPerPage": 0, "sortBy": None if video else self.sort_key,
                                 "descending": False if video else self.descending, "rowsNumber": len(rows)}
        self.table.update()

    def _render_actions(self, run: RunState) -> None:
        results = dict(run.rows)
        watching, ghost = self._watching, self._ghost
        watched = results.get(watching) if watching is not None else None
        video = run.video is not None
        others = [] if video else [label for label, r in run.rows if label != watching and is_playable(r)]
        self._quiet = True
        try:
            self.ghost_menu.set_options(others, value=ghost if ghost in others else None)
            self.ghost_box.value = ghost in others
        finally:
            self._quiet = False
        self.actions.set_visibility(bool(run.rows))
        for element in (self.ghost_box, self.ghost_menu, self.export_button):
            element.set_visibility(not video)          # a video run has one movement and no reference file
        self.ghost_box.set_enabled(bool(others) and watched is not None)
        self.ghost_menu.set_enabled(bool(others) and watched is not None)
        hs = self._hs
        self.export_button.set_enabled(watched is not None and watched.status == "feasible" and not run.running
                                       and not hs.running)
        self.save_button.set_enabled(bool(run.rows) and not run.running)
        label = watching if watched is not None and watched.status == "feasible" else None
        self.export_button.set_text(f"{EXPORT} for {label}" if label else EXPORT)
        self.generate_button.set_enabled(can_generate(run, hs, watching=watching))
        self.generate_button.set_text(GENERATING if hs.running else f"{GENERATE} for {watching}" if watched is not None
                                      else GENERATE)
        built = hs.holder is not None and hs.holder.outcome == "built" and hs.result is watched and not hs.running
        self.download_holder_button.set_enabled(built and not run.running)
        self._show_holder_lines(hs)

    def _show_holder_lines(self, hs: HolderState) -> None:
        """The holder's sentences, one line each. A replay with hits is first, in bold dark orange (legible on white,
        and unlike the error colour); a holder that was not built is in the error colour."""
        lines = shown_holder_lines(hs)
        hits = hs.replay is not None and hs.replay.outcome == "hits"
        failed = hs.holder is None or hs.holder.outcome != "built"
        self.holder_box.clear()
        with self.holder_box:
            for i, line in enumerate(lines):
                colour = HIT_CLASSES if hits and i == 0 else "text-negative" if failed and i == 0 else ""
                ui.label(line).classes(f"text-sm {colour}".strip())
        self.holder_box.set_visibility(bool(lines))
