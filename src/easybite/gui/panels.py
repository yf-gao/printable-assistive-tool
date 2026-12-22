"""The setup column: person, conditions with "edit values", utensil, holder, dish, pose, and the two run buttons.

``SetupPanel`` writes every change into its ``GuiState`` and then calls
``on_change``; the page rebuilds the model from the state and shows any
mistake back through ``show_error``, beside the field that caused it. The
run buttons are made here and wired by the page.

The HOLDER group (clip, scale factor, closed end, band position, "edit
holder settings", the fit line) writes the ``holder_*`` fields and calls
``on_holder_change`` instead, since a holder field changes the band and
nothing else (the page then calls ``show_band`` with what it worked out).

The VIDEO group goes directly under CONDITIONS; the page builds it there
through the ``video`` callback. In video mode the page calls ``lock`` with
the values a track decides: the PERSON, CONDITIONS and DISH groups then show
them, read-only, and the state keeps what was typed for when the track is
cleared (``lock(None)``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from nicegui import events, run as nicegui_run, ui

from easybite.condition import list_presets, load_condition, save_user_condition
from easybite.gui.hand_dialog import HandDialog
from easybite.gui.state import (MAX_UPLOAD_BYTES, GuiState, clips_folder, condition_to_save, editable_values,
                                edits_still_listed, fit_words, holder_values, pose_label, save_uploaded_clip,
                                save_uploaded_utensil, uploaded_clips, uploaded_hands, uploaded_utensils, utensil_kind,
                                utensils_folder)
from easybite.holder.assemble import CONTOURED_CLIP
from easybite.pose import POSE_FIELDS
from easybite.scene import DISHES
from easybite.utensil import KINDS
from easybite.values import ConfigError

MOVEMENT_NOTE = "Changing these changes how the simulated person moves, not only the order of the list."
_TABLE_FIELDS = ("seat_height_cm", "table_height_cm", "edge_distance_cm")
# The number fields of the PERSON and DISH groups, which a track makes read-only (``lock``).
_LOCKED_NUMBERS = ("height_cm", "weight_kg", "from_edge_cm", "sideways_cm", "radius_cm", *_TABLE_FIELDS)
# Those a track makes play no part, hidden while locked: the weight and the dish's numbers.
_HIDDEN_WHEN_LOCKED = ("weight_kg", "from_edge_cm", "sideways_cm", "radius_cm")
# Number fields of the state: (field, label, unit).
_PERSON = (("height_cm", "Height", "cm"), ("weight_kg", "Weight", "kg"))
_DISH = (("from_edge_cm", "From table edge", "cm"), ("sideways_cm", "Sideways", "cm"),
         ("radius_cm", "Variation radius", "cm"))
_TABLE = (("seat_height_cm", "Seat height", "cm"), ("table_height_cm", "Table height", "cm"),
          ("edge_distance_cm", "Distance to table edge", "cm"))
_VALUE_GROUPS = (("condition", "Condition values"), ("movement", "Movement preference"), ("bite", "Bite"),
                 ("phases", "Phase durations"), ("cost", "Cost balance"), ("search", "Search"))
# Messages shown under a group of controls rather than on one number field.
_MESSAGE_PLACES = ("conditions", "utensil", "scoop", "upload", "dishes", "dish_position", "save",
                   "holder_hand", "holder_clip", "holder_closed_end", "holder_edits", "holder_upload")
_KEPT_MESSAGES = ("upload", "save", "holder_upload")      # not those of the last mistake in the setup
EXAMPLE_BAND = "example band"
MODEL_HAND = "model hand (default)"
CONTOURED_BAND = "contoured to hand"
PLACING = "Placing the band on the uploaded hand…"
CLOSED_ENDS = {"thumb": "thumb side", "little_finger": "little-finger side"}
CLIP_UPLOAD, UTENSIL_UPLOAD, ADD_HAND = "clip-upload", "utensil-upload", "add-hand"      # markers, for tests


def heading(text: str) -> None:
    """A group's heading in the setup column, in capitals (the VIDEO group's too)."""
    ui.label(text).classes("text-xs font-bold tracking-wider text-grey-8 mt-3")


class SetupPanel:
    """The setup column of one page, for ``state``."""

    def __init__(self, state: GuiState, on_change: Callable[[], None],
                 on_holder_change: Callable[[], None] | None = None,
                 video: Callable[[], None] | None = None) -> None:
        self.state = state
        self._on_change = on_change
        self._on_holder_change = on_holder_change or on_change
        self._video = video
        self._quiet = False
        self._showing = False                   # fields are being set to show values, not typed: keep nothing
        self._locked: dict[str, object] | None = None
        self._condition_boxes: dict[str, ui.checkbox] = {}
        self._dish_boxes: dict[str, ui.checkbox] = {}
        self._numbers: dict[str, ui.number] = {}
        self._pose_numbers: dict[str, ui.number] = {}
        self._edit_numbers: dict[str, ui.number] = {}
        self._holder_numbers: dict[str, ui.number] = {}
        self._sources: dict[str, ui.label] = {}
        self._holder_sources: dict[str, ui.label] = {}
        self._messages: dict[str, ui.label] = {}
        self._build()

    # --- the column ---------------------------------------------------------------------------------

    def _build(self) -> None:
        heading("PERSON")
        with ui.row().classes("w-full no-wrap gap-2"):
            for name, label, unit in _PERSON:
                self._number(name, label, unit)
        self._arm = ui.radio(["right", "left"], value=self.state.arm,
                             on_change=lambda e: self._set("arm", e.value)).props("inline dense")

        heading("CONDITIONS")
        self._conditions = ui.column().classes("w-full gap-0")
        self._render_conditions()
        self._message("conditions")
        with ui.expansion("edit values").classes("w-full").props("dense") as self._values_expansion:
            self._values = ui.column().classes("w-full gap-1")
            self._render_values()
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                self._save_name = ui.input("Save as my condition", placeholder="a name").props("dense") \
                    .classes("grow")
                ui.button("Save", on_click=self._save_condition).props("flat dense")
            self._message("save")

        if self._video is not None:
            self._video()                       # the VIDEO group, built by the page

        heading("UTENSIL")
        with ui.row().classes("w-full items-center no-wrap gap-2"):
            self._utensils = ui.radio(self._utensil_options(), value=self.state.utensil,
                                      on_change=self._utensil_chosen).props("inline dense")
            ui.button("+ add", on_click=lambda: self._upload_dialog.open()).props("flat dense no-caps")
        self._scoops = ui.row().classes("gap-2")
        with self._scoops:
            ui.checkbox("pitch scoop", value=self.state.scoop_pitch,
                        on_change=lambda e: self._set("scoop_pitch", e.value)).props("dense")
            ui.checkbox("roll scoop", value=self.state.scoop_roll,
                        on_change=lambda e: self._set("scoop_roll", e.value)).props("dense")
        self._scoops.set_visibility(utensil_kind(self.state.utensil) != "fork")
        self._message("scoop")
        self._message("utensil")
        with ui.dialog() as self._upload_dialog, ui.card().classes("w-96"):
            ui.label("Add a utensil").classes("text-base font-medium")
            ui.label("Choose its STL file and its .toml description together "
                     f"(at most {MAX_UPLOAD_BYTES // 1_000_000} MB each).").classes("text-sm text-grey-8")
            ui.upload(multiple=True, auto_upload=True, max_file_size=MAX_UPLOAD_BYTES, max_files=2,
                      on_multi_upload=self._uploaded,
                      on_rejected=lambda: self._show_message(
                          "upload", f"Each file must be at most {MAX_UPLOAD_BYTES // 1_000_000} MB, two at most.")) \
                .props("flat bordered accept=.stl,.toml").classes("w-full").mark(UTENSIL_UPLOAD)
            self._message("upload")
            ui.button("Close", on_click=self._upload_dialog.close).props("flat")

        self._build_holder()

        heading("DISH")
        with ui.row().classes("gap-2"):
            for kind in DISHES:
                self._dish_boxes[kind] = ui.checkbox(
                    kind, value=kind in self.state.dishes,
                    on_change=lambda e, kind=kind: self._dish_ticked(kind, e.value)).props("dense")
        self._message("dishes")
        for name, label, unit in _DISH:
            self._number(name, label, unit)
        self._message("dish_position")
        with ui.expansion("Table and chair").classes("w-full").props("dense") as self._table_expansion:
            for name, label, unit in _TABLE:
                self._number(name, label, unit)

        heading("POSE")
        for title, fields in (("offsets", POSE_FIELDS[:3]), ("angles", POSE_FIELDS[3:])):
            ui.label(title).classes("text-xs text-grey-7")
            with ui.row().classes("w-full no-wrap gap-2"):
                for name in fields:
                    label, unit = pose_label(name)
                    self._pose_numbers[name] = ui.number(
                        label, value=getattr(self.state.pose, name), suffix=unit,
                        on_change=lambda e, name=name: self._set_pose(name, e.value)) \
                        .props("dense debounce=300").without_auto_validation().classes("w-1/3")

        with ui.column().classes("w-full gap-2 mt-4"):
            # Wired, and enabled, by the part of the page that runs poses.
            self.score_button = ui.button("Score this pose").classes("w-full")
            self.search_button = ui.button("Search for best poses").props("outline").classes("w-full")
            for button in (self.score_button, self.search_button):
                button.disable()
            self.search_hint = ui.label().classes("text-xs text-grey-7")

    def _build_holder(self) -> None:
        heading("HOLDER")
        self.hand_dialog = HandDialog(self._hand_saved, arm=lambda: self._arm.value)
        with ui.row().classes("w-full items-center no-wrap gap-2"):
            self._hands = ui.select(self._hand_options(), value=self.state.holder_hand or "", label="Hand",
                                    on_change=lambda e: self._hand_chosen(e.value)).props("dense").classes("grow")
            ui.button("+ add", on_click=lambda: self.hand_dialog.open()).props("flat dense no-caps").mark(ADD_HAND)
        self._message("holder_hand")
        with ui.row().classes("w-full items-center no-wrap gap-2"):
            self._clips = ui.select(self._clip_options(), value=self.state.holder_clip, label="Clip",
                                    on_change=lambda e: self._clip_chosen(e.value)) \
                .props("dense").classes("grow")
            ui.button("+ add", on_click=lambda: self._clip_dialog.open()).props("flat dense no-caps")
        self._message("holder_clip")
        with ui.dialog() as self._clip_dialog, ui.card().classes("w-96"):
            ui.label("Add a clip").classes("text-base font-medium")
            ui.label("Choose its STL file and its .toml description together "
                     f"(at most {MAX_UPLOAD_BYTES // 1_000_000} MB each).").classes("text-sm text-grey-8")
            ui.upload(multiple=True, auto_upload=True, max_file_size=MAX_UPLOAD_BYTES, max_files=2,
                      on_multi_upload=self._clip_uploaded,
                      on_rejected=lambda: self._show_message(
                          "holder_upload", f"Each file must be at most {MAX_UPLOAD_BYTES // 1_000_000} MB, two at most.")) \
                .props("flat bordered accept=.stl,.toml").classes("w-full").mark(CLIP_UPLOAD)
            self._message("holder_upload")
            ui.button("Close", on_click=self._clip_dialog.close).props("flat")
        self._number("holder_scale", "Scale factor", "")
        self._numbers["holder_scale"].props("stack-label")
        self._show_scale()
        ui.label("closed end").classes("text-xs text-grey-7")
        ui.radio(CLOSED_ENDS, value=self.state.holder_closed_end,
                 on_change=lambda e: self._set("holder_closed_end", e.value)).props("inline dense")
        self._message("holder_closed_end")
        ui.checkbox("strap openings", value=self.state.holder_strap_openings,
                    on_change=lambda e: self._set("holder_strap_openings", e.value)).props("dense")
        self._number("holder_toward_fingers_mm", "Band position toward fingers", "mm")
        self._holder_fit = ui.label().classes("text-xs text-grey-8")
        self._holder_notes = ui.column().classes("w-full gap-0")
        with ui.expansion("edit holder settings").classes("w-full").props("dense") as self._holder_expansion:
            self._render_holder_values()
        self._message("holder_edits")

    def _clip_options(self) -> dict[str, str]:
        contoured = {} if self.state.holder_hand is None else {CONTOURED_CLIP: CONTOURED_BAND}
        return {**contoured, "example": EXAMPLE_BAND, **{str(p): p.stem for p in uploaded_clips()}}

    def _hand_options(self) -> dict[str, str]:
        return {"": MODEL_HAND, **{str(p): p.stem for p in uploaded_hands()}}

    def _clip_chosen(self, clip: str) -> None:
        self._set("holder_clip", clip)
        self._show_scale()

    def _show_scale(self) -> None:
        """The scale factor, but not for a band shaped to the hand, which is built to its size."""
        self._numbers["holder_scale"].set_visibility(self.state.holder_clip != CONTOURED_CLIP)

    def _hand_chosen(self, hand: str) -> None:
        if not self._showing:
            self._use_hand(hand or None, contoured=self.state.holder_hand is None)

    def _hand_saved(self, path) -> None:
        self._showing = True
        try:
            self._hands.set_options(self._hand_options(), value=str(path))
        finally:
            self._showing = False
        self._use_hand(str(path), contoured=True)

    def _use_hand(self, hand: str | None, contoured: bool) -> None:
        """Use an uploaded hand, or the model hand for ``None``, as one change with the clip that goes with it:
        ``contoured`` chooses the band shaped to the hand, which the model hand never has."""
        self.state.holder_hand = hand
        if hand is not None and contoured:
            self.state.holder_clip = CONTOURED_CLIP
        elif hand is None and self.state.holder_clip == CONTOURED_CLIP:
            self.state.holder_clip = "example"
        self._showing = True
        try:
            self._clips.set_options(self._clip_options(), value=self.state.holder_clip)
        finally:
            self._showing = False
        self._show_scale()
        self._holder_changed()

    def band_pending(self) -> None:
        """Say that a band is being placed on an uploaded hand: a large scan takes seconds the first time."""
        self._holder_fit.set_text(PLACING)

    def _render_holder_values(self) -> None:
        self._holder_numbers, self._holder_sources = {}, {}
        try:
            rows = holder_values(self.state)
        except ConfigError as e:
            ui.label(str(e)).classes("text-negative text-sm")
            return
        for row in rows:
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                self._holder_numbers[row.key] = ui.number(
                    row.label, value=row.value, suffix=row.unit,
                    on_change=lambda e, key=row.key: self._holder_edited(key, e.value)) \
                    .props("dense debounce=300").without_auto_validation().classes("grow").mark(row.key)
                self._holder_sources[row.key] = ui.label(row.source).classes("text-xs text-grey-7 w-28 text-right")

    def _holder_edited(self, key: str, value) -> None:
        if self._quiet:
            return
        self.state.holder_edits[key] = value
        self._holder_sources[key].set_text("user")
        self._holder_changed()

    def show_band(self, fit, notes, prefill: float | None) -> None:
        """Show the fit line (``fit`` is a ``BandFit`` or ``None``) with the band's warnings, and the prefilled scale factor."""
        scale = self._numbers["holder_scale"]
        if prefill is None:
            scale.props(remove="placeholder")
        else:
            scale.props(f"placeholder={prefill:.2f}")
        self._holder_fit.set_text(fit_words(fit) if fit is not None else "")
        self._holder_notes.clear()
        with self._holder_notes:
            for note in notes:
                ui.label(note).classes("text-xs text-orange-10")

    def _number(self, name: str, label: str, unit: str) -> None:
        self._numbers[name] = ui.number(label, value=getattr(self.state, name), suffix=unit,
                                        on_change=lambda e: self._set(name, e.value)) \
            .props("dense debounce=300").without_auto_validation().classes("w-full")

    def _message(self, place: str) -> None:
        self._messages[place] = ui.label().classes("text-negative text-sm")
        self._messages[place].set_visibility(False)

    # --- conditions and their values ----------------------------------------------------------------

    def _render_conditions(self) -> None:
        self._conditions.clear()
        self._condition_boxes = {}
        with self._conditions:
            for name in list_presets():
                if name == "healthy":
                    continue
                try:
                    title = load_condition(name).name
                except ConfigError as e:
                    ui.label(f"{name}: {e}").classes("text-negative text-sm")
                    continue
                self._condition_boxes[name] = ui.checkbox(
                    title, value=name in self.state.ticked_conditions,
                    on_change=lambda e, name=name: self._condition_ticked(name, e.value)).props("dense")

    def _render_values(self) -> None:
        self._values.clear()
        self._edit_numbers, self._sources = {}, {}
        try:
            rows = editable_values(self.state)
        except ConfigError as e:
            with self._values:
                ui.label(str(e)).classes("text-negative text-sm")
            return
        with self._values:
            for group, title in _VALUE_GROUPS:
                ui.label(title).classes("text-sm font-medium mt-2")
                if group == "movement":
                    ui.label(MOVEMENT_NOTE).classes("text-xs text-grey-7")
                members = [r for r in rows if r.group == group]
                if not members:
                    ui.label("Tick a condition to edit its values.").classes("text-xs text-grey-7")
                for row in members:
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        self._edit_numbers[row.key] = ui.number(
                            row.label, value=row.value, suffix=row.unit,
                            on_change=lambda e, key=row.key: self._edited(key, e.value)) \
                            .props("dense debounce=300").without_auto_validation().classes("grow").mark(row.key)
                        self._sources[row.key] = ui.label(row.source).classes("text-xs text-grey-7 w-28 text-right")

    def _condition_ticked(self, name: str, ticked: bool) -> None:
        if self._showing:
            return
        ticked_now = [c for c in self.state.ticked_conditions if c != name]
        self.state.ticked_conditions = ticked_now + [name] if ticked else ticked_now
        try:
            self.state.edits = edits_still_listed(self.state)
        except ConfigError:
            pass                    # the page shows the message; the edits stay until it is fixed
        self._render_values()
        self._changed()

    def _edited(self, key: str, value) -> None:
        self.state.edits[key] = value
        self._sources[key].set_text("user")
        self._changed()

    def _save_condition(self) -> None:
        self._hide_message("save")
        try:
            stem = save_user_condition(condition_to_save(self.state, self._save_name.value or ""))
        except ConfigError as e:
            self._show_message("save", str(e))
            return
        self.state.ticked_conditions = [stem]
        self.state.edits = {k: v for k, v in self.state.edits.items() if not k.startswith("joint.")}
        self._render_conditions()
        self._render_values()
        ui.notify(f"Saved as {self._save_name.value.strip()!r}; it is now the ticked condition.")
        self._changed()

    # --- utensil ------------------------------------------------------------------------------------

    def _utensil_options(self) -> dict[str, str]:
        return {**{kind: kind for kind in KINDS}, **{str(p): p.stem for p in uploaded_utensils()}}

    def _utensil_chosen(self, e: events.ValueChangeEventArguments) -> None:
        self._scoops.set_visibility(self._locked is None and utensil_kind(e.value) != "fork")
        self._set("utensil", e.value)

    async def _uploaded(self, e: events.MultiUploadEventArguments) -> None:
        path = await self._keep_upload(e, "upload", save_uploaded_utensil, utensils_folder(), self._upload_dialog)
        if path is not None:
            self._utensils.set_options(self._utensil_options(), value=str(path))

    async def _clip_uploaded(self, e: events.MultiUploadEventArguments) -> None:
        path = await self._keep_upload(e, "holder_upload", save_uploaded_clip, clips_folder(), self._clip_dialog)
        if path is not None:
            self._clips.set_options(self._clip_options(), value=str(path))

    async def _keep_upload(self, e: events.MultiUploadEventArguments, place: str, save, folder, dialog):
        """Keep the STL and its description just uploaded with ``save``; its path, or ``None`` after showing why not."""
        self._hide_message(place)
        try:
            stls = [f for f in e.files if f.name.lower().endswith(".stl")]
            descriptions = [f for f in e.files if f.name.lower().endswith(".toml")]
            if len(e.files) != 2 or len(stls) != 1 or len(descriptions) != 1:
                self._show_message(place, "Choose the STL file and its .toml description together.")
                return None
            if any(f.size() > MAX_UPLOAD_BYTES for f in e.files):
                self._show_message(place, f"Each file must be at most {MAX_UPLOAD_BYTES // 1_000_000} MB.")
                return None
            try:
                stl_bytes, desc_bytes = await stls[0].read(), await descriptions[0].read()
                path = await nicegui_run.io_bound(save, stls[0].name, stl_bytes, desc_bytes, folder)
            except ConfigError as error:
                self._show_message(place, str(error))
                return None
        finally:
            e.sender.reset()
        dialog.close()
        return path

    # --- dish ---------------------------------------------------------------------------------------

    def _dish_ticked(self, kind: str, ticked: bool) -> None:
        if self._showing:
            return
        chosen = set(self.state.dishes) | {kind} if ticked else set(self.state.dishes) - {kind}
        self._set("dishes", [d for d in DISHES if d in chosen])

    def set_dish_position(self, from_edge_cm: float, sideways_cm: float) -> None:
        """Show a dish position set elsewhere (a drag) in the two fields, without calling ``on_change``."""
        self._quiet = True
        try:
            for name, value in (("from_edge_cm", from_edge_cm), ("sideways_cm", sideways_cm)):
                setattr(self.state, name, value)
                self._numbers[name].value = value
        finally:
            self._quiet = False

    def set_pose(self, pose) -> None:
        """Show ``pose`` in the six POSE fields and keep it, without calling ``on_change``."""
        self._quiet = True
        try:
            self.state.pose = pose
            for name, field in self._pose_numbers.items():
                field.value = getattr(pose, name)
                field.error = None
        finally:
            self._quiet = False

    # --- video mode ---------------------------------------------------------------------------------

    def lock(self, values: dict[str, object] | None) -> None:
        """Make the PERSON, CONDITIONS and DISH groups read-only and show ``values`` in them; ``None`` undoes it.

        ``values`` are by ``GuiState`` field name (``height_cm``, ``arm`` and
        the table's numbers); a locked field not named keeps showing the
        state's value. While locked no condition and no dish is ticked, "edit
        values" is closed and the scoop tick boxes are hidden, and so are
        Weight (it only scales the model's masses, and a video run is
        kinematic) and the dish's three numbers (a track has no dish): they
        play no part. With ``None`` every field shows the state's own value
        again, as it was, those hidden included; nothing happens when nothing
        was locked. The state is never changed here.
        """
        if values is None and self._locked is None:
            return
        self._locked = dict(values) if values is not None else None
        locked = values is not None
        shown = {**{name: getattr(self.state, name) for name in _LOCKED_NUMBERS}, "arm": self.state.arm,
                 **(values or {})}
        self._showing = True
        try:
            for name in _LOCKED_NUMBERS:
                self._numbers[name].value = shown[name]
                self._numbers[name].set_enabled(not locked)
            for name in _HIDDEN_WHEN_LOCKED:
                self._numbers[name].set_visibility(not locked)
            self._arm.value = shown["arm"]
            self._arm.set_enabled(not locked)
            for name, box in self._condition_boxes.items():
                box.value = not locked and name in self.state.ticked_conditions
                box.set_enabled(not locked)
            for kind, box in self._dish_boxes.items():
                box.value = not locked and kind in self.state.dishes
                box.set_enabled(not locked)
            if locked:
                self._values_expansion.value = False
            self._values_expansion.set_enabled(not locked)
            self._scoops.set_visibility(not locked and utensil_kind(self.state.utensil) != "fork")
        finally:
            self._showing = False

    # --- changes and mistakes -----------------------------------------------------------------------

    def _set(self, name: str, value) -> None:
        if self._showing:
            return
        setattr(self.state, name, value)
        if name.startswith("holder_"):
            self._holder_changed()
        else:
            self._changed()

    def _set_pose(self, name: str, value) -> None:
        field = self._pose_numbers[name]
        try:
            self.state.pose = replace(self.state.pose, **{name: value})
        except ConfigError as e:
            field.error = str(e)
            return
        field.error = None
        self._changed()

    def _changed(self) -> None:
        if not self._quiet:
            self._on_change()

    def _holder_changed(self) -> None:
        if not self._quiet:
            self._on_holder_change()

    def _show_message(self, place: str, text: str) -> None:
        self._messages[place].set_text(text)
        self._messages[place].set_visibility(True)

    def _hide_message(self, place: str) -> None:
        self._messages[place].set_visibility(False)

    def clear_errors(self) -> None:
        """Take away the messages of the last mistake in the setup (not those of uploads and saving)."""
        for field in (*self._numbers.values(), *self._edit_numbers.values(), *self._holder_numbers.values()):
            field.error = None
        for place in _MESSAGE_PLACES:
            if place not in _KEPT_MESSAGES:
                self._hide_message(place)

    def clear_holder_errors(self) -> None:
        """Take away the messages of the last mistake in the HOLDER group."""
        for field in (*self._holder_numbers.values(), self._numbers["holder_scale"],
                      self._numbers["holder_toward_fingers_mm"]):
            field.error = None
        for place in ("holder_hand", "holder_clip", "holder_closed_end", "holder_edits"):
            self._hide_message(place)

    def show_error(self, error: ConfigError) -> None:
        """Show ``error`` beside the field that caused it (``FieldError.field``), opening its group if closed."""
        self.clear_errors()
        place, message = getattr(error, "field", "conditions"), str(error)
        if place in self._numbers:
            self._numbers[place].error = message
            if place in _TABLE_FIELDS:
                self._table_expansion.value = True
        elif place in self._edit_numbers:
            self._edit_numbers[place].error = message
            self._values_expansion.value = True
        elif place in self._holder_numbers:
            self._holder_numbers[place].error = message
            self._holder_expansion.value = True
        else:
            self._show_message(place if place in self._messages else "conditions", message)
