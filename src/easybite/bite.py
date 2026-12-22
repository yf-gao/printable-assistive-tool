"""What one bite is: a timeline of segments, the scoop's path and tilt, the forces, and the rules.

A bite is a fixed sequence of segments (``timeline``): reach in over the
dish, a scoop stroke (spoon) or a press (fork), lift, carry, enter the
mouth, return. Each segment says whether food is on the utensil, how far
from vertical the utensil's up may lean, and which groups must stay apart.

**The rules** are written once, as CasADi expressions of the posture ``q``,
the scoop choice ``choice`` (heading, offset_x, offset_y) and the model
parameters ``p`` (``symbolic.Params.vector``), in ``rule_expressions`` and
``choice_expressions``. A value at or below 0 means the rule holds; about 1
means clearly broken. The numeric functions (``rule_values``,
``scoop_target``, ``press_target``, ``external_force``, ``choice_values``)
evaluate those same expressions at numbers. The one exception: with
``exact_collisions`` the collision values use MuJoCo's exact distances,
put through the same formula.

**Instants on a boundary** belong to the earlier segment (``segment_at``),
which decides the segment's rules: up tolerance, food, pairs and force. The
stroke's and the press's path rules hold on the closed interval of their
segment, so the path's first point is asked for at the instant the reach
ends.

All task numbers come from ``[bite]`` of the defaults each call. Two
scale constants are fixed here: the 5° by which an angle value grows by 1
and the 2 mm by which a collision value grows by 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import casadi as cs
import numpy as np

from easybite.condition import JOINTS
from easybite.model import SimModel
from easybite.symbolic import Params, SymModel, params_of, sym_of
from easybite.values import ConfigError, Sourced, number

ScoopStyle = Literal["pitch", "roll_left", "roll_right"]
STYLES: tuple[str, ...] = ("pitch", "roll_left", "roll_right")
KINDS: tuple[str, ...] = ("spoon", "fork")

# Pairs kept apart in every segment; utensil–head is added in every segment except mouth.
PAIRS: tuple[tuple[str, str], ...] = (
    ("utensil", "trunk"), ("utensil", "rim"), ("utensil", "dish_floor"), ("utensil", "table"),
    ("hand", "table"), ("hand", "trunk"), ("hand", "head"), ("hand", "rim"),
    ("forearm", "table"), ("forearm", "trunk"), ("forearm", "rim"),
    ("upper_arm", "table"),
)
_UTENSIL_HEAD = ("utensil", "head")

ANGLE_SCALE_RAD = math.radians(5.0)       # an angle value grows by 1 this far past its tolerance
COLLISION_SCALE_M = 0.002                 # a collision value grows by 1 this far inside the margin
_TIME_EPS = 1e-9                          # instants this close count as equal
_UP = cs.DM([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Segment:
    name: Literal["reach_in", "stroke", "press", "lift", "carry", "mouth", "return"]
    phase: Literal["load", "carry", "mouth", "return"]
    t0: float
    t1: float
    up_tolerance_deg: float | None        # utensil up against vertical, for the whole segment
    food_on: bool
    pairs: tuple[tuple[str, str], ...]    # group pairs that must stay apart


@dataclass(frozen=True)
class Timeline:
    kind: Literal["spoon", "fork"]
    style: ScoopStyle | None
    segments: tuple[Segment, ...]
    T: float

    def segment_at(self, t: float) -> Segment:
        """The segment running at ``t``; an instant on a boundary belongs to the earlier segment."""
        if not (-_TIME_EPS <= t <= self.T + _TIME_EPS):
            raise ValueError(f"t = {t:g} s is outside the bite (0 to {self.T:g} s)")
        return next((seg for seg in self.segments if t <= seg.t1 + _TIME_EPS), self.segments[-1])

    def key_instants(self) -> list[float]:
        """0, every segment boundary, and the middle of the stroke (or press) and of the carry."""
        middles = [(seg.t0 + seg.t1) / 2 for seg in self.segments if seg.name in ("stroke", "press", "carry")]
        return sorted([0.0, *(seg.t1 for seg in self.segments), *middles])

    def named(self, name: str) -> Segment | None:
        return next((seg for seg in self.segments if seg.name == name), None)


@dataclass(frozen=True)
class ScoopChoice:
    heading: float = 0.0      # direction of the stroke about vertical, radians from world x
    offset_x: float = 0.0     # stroke centre relative to the dish centre, metres
    offset_y: float = 0.0

    def vector(self) -> np.ndarray:
        """The choice as the ``choice`` vector the expressions take: heading, offset_x, offset_y."""
        return np.array([self.heading, self.offset_x, self.offset_y], dtype=float)


@dataclass(frozen=True)
class ConstraintValue:
    name: str
    group: Literal["task", "strength", "collision"]
    subject: str
    value: float


# --- numbers from [bite] --------------------------------------------------------------------

# Largest angle tolerance allowed so tolerance + ANGLE_SCALE_RAD does not cross 180° and invert _angle_form.
_MAX_ANGLE_TOLERANCE_DEG = 180.0 - math.degrees(ANGLE_SCALE_RAD)


def _bite(defaults: dict, key: str, least: Literal["any", "zero", "positive"] = "positive") -> float:
    return number(defaults, "bite", key, least=None if least == "any" else least)


def _angle_tolerance(defaults: dict, key: str) -> float:
    """An angle tolerance in degrees from ``[bite]``, checked to stay within (0, 175°]."""
    deg = _bite(defaults, key)
    if deg > _MAX_ANGLE_TOLERANCE_DEG:
        raise ConfigError(f"bite.{key} must be at most {_MAX_ANGLE_TOLERANCE_DEG:g} degrees, got {deg:g}")
    return deg


def _press_fraction(defaults: dict) -> float:
    """The last fraction of the press in which the fork pushes, in (0, 1]."""
    fraction = _bite(defaults, "fork_press_fraction")
    if fraction > 1:
        raise ConfigError(f"bite.fork_press_fraction must be at most 1, got {fraction:g}")
    return fraction


def _bite_key(defaults: dict) -> tuple:
    """Every [bite] number, to tell apart functions built from different defaults."""
    return tuple(sorted((k, v.value) for k, v in defaults.get("bite", {}).items() if isinstance(v, Sourced)))


# --- the timeline -----------------------------------------------------------------------------

def timeline(kind: Literal["spoon", "fork"], style: ScoopStyle | None, defaults: dict) -> Timeline:
    """The segments of one bite with a spoon (scooped in ``style``) or a fork (``style`` None)."""
    if kind == "spoon":
        if style not in STYLES:
            raise ValueError(f"a spoon's scoop style is one of {', '.join(STYLES)}, got {style!r}")
        load, load_s = "stroke", _bite(defaults, "stroke_s")
        up = _angle_tolerance(defaults, "spoon_level_tolerance_deg")
    elif kind == "fork":
        if style is not None:
            raise ValueError(f"a fork has no scoop style, got {style!r}")
        load, load_s = "press", _bite(defaults, "press_s")
        up = _angle_tolerance(defaults, "fork_carry_tolerance_deg")
    else:
        raise ValueError(f"the utensil kind is one of {', '.join(KINDS)}, got {kind!r}")
    rows = (("reach_in", "load", _bite(defaults, "reach_in_s"), None, False),
            (load, "load", load_s, None, False),
            ("lift", "load", _bite(defaults, "lift_s"), up, True),
            ("carry", "carry", _bite(defaults, "carry_s"), up, True),
            ("mouth", "mouth", _bite(defaults, "mouth_s"), up, True),
            ("return", "return", _bite(defaults, "return_s"), None, False))
    segments, t = [], 0.0
    for name, phase, duration, tolerance, food in rows:
        pairs = PAIRS if name == "mouth" else (*PAIRS, _UTENSIL_HEAD)
        segments.append(Segment(name, phase, t, t + duration, tolerance, food, pairs))
        t += duration
    return Timeline(kind, style, tuple(segments), t)


@dataclass(frozen=True)
class _Instant:
    """What kind of instant ``t`` is: everything that decides which rules hold there."""

    segment: int        # index of segment_at(t)
    start: bool         # t = 0
    end: bool           # t = T
    mouth_end: bool     # the last instant of the mouth segment
    on_path: bool       # inside the closed interval of the stroke or press
    pushing: bool       # in the last part of the press, where it pushes


def _instant(tl: Timeline, t: float, defaults: dict) -> tuple[_Instant, float]:
    """The kind of instant ``t`` is, and how far along the stroke or press it is (0 off it)."""
    seg = tl.segment_at(t)
    load = tl.segments[1]
    on_path = load.t0 - _TIME_EPS <= t <= load.t1 + _TIME_EPS
    s = min(max((t - load.t0) / (load.t1 - load.t0), 0.0), 1.0) if on_path else 0.0
    mouth = tl.named("mouth")
    return _Instant(segment=tl.segments.index(seg), start=abs(t) <= _TIME_EPS, end=abs(t - tl.T) <= _TIME_EPS,
                    mouth_end=abs(t - mouth.t1) <= _TIME_EPS, on_path=on_path,
                    pushing=seg.name == "press" and s >= 1.0 - _press_fraction(defaults)), s


# --- value forms ------------------------------------------------------------------------------

def _distance(a, b, tolerance: float):
    """``(‖a − b‖² − τ²) / τ²``."""
    return (cs.sumsqr(a - b) - tolerance**2) / tolerance**2


def _angle_form(cos_between, tolerance: float):
    if not (0.0 < tolerance <= math.pi - ANGLE_SCALE_RAD + 1e-12):
        raise ConfigError(f"angle tolerance must be in (0, {_MAX_ANGLE_TOLERANCE_DEG:g}] degrees, "
                          f"got {math.degrees(tolerance):g}")
    return (math.cos(tolerance) - cos_between) / (math.cos(tolerance) - math.cos(tolerance + ANGLE_SCALE_RAD))


def _angle(u, v, tolerance: float):
    """Angle between unit vectors ``u`` and ``v`` against ``tolerance`` (radians)."""
    return _angle_form(cs.dot(u, v), tolerance)


def _turn(R, R_target, tolerance: float):
    """Rotation between ``R`` and ``R_target`` against ``tolerance`` (radians)."""
    return _angle_form((cs.trace(cs.mtimes(R_target.T, R)) - 1.0) / 2.0, tolerance)


def _collision(margin, clearance):
    """``(margin − clearance) / 2 mm``."""
    return (margin - clearance) / COLLISION_SCALE_M


# --- path and force ---------------------------------------------------------------------------

def _heading(choice):
    return cs.vertcat(cs.cos(choice[0]), cs.sin(choice[0]), 0.0)


def _scoop_path(style: str, s, choice, food_centre, defaults: dict):
    """Working end position and target axes (columns handle toward tip, left, up) at ``s`` along the stroke."""
    L = _bite(defaults, "scoop_stroke_cm") / 100.0
    depth = _bite(defaults, "scoop_depth_cm", "zero") / 100.0
    entry = math.radians(_bite(defaults, "scoop_entry_tilt_deg", "any"))
    d = _heading(choice)
    c = food_centre + cs.vertcat(choice[1], choice[2], 0.0)
    position = c + d * L * (s - 0.5) - _UP * depth * cs.sin(math.pi * s)
    theta = entry * (1 + cs.cos(math.pi * s)) / 2
    if style == "pitch":
        x = cs.cos(theta) * d - cs.sin(theta) * _UP
        y = cs.cross(_UP, d)
    else:
        sigma = 1.0 if style == "roll_left" else -1.0
        y_h = sigma * d
        x = cs.cross(y_h, _UP)
        alpha = -sigma * theta
        y = cs.cos(alpha) * y_h + cs.sin(alpha) * _UP
    return position, cs.horzcat(x, y, cs.cross(x, y))


def _press_path(s, food_centre, defaults: dict):
    """Working end position at ``s`` along the press: from the descent above the food down to it."""
    return food_centre + _UP * (_bite(defaults, "fork_descent_cm", "zero") / 100.0) * (1 - s)


def _force(tl: Timeline, inst: _Instant, choice, defaults: dict):
    """World force on the working end: the food's drag in the stroke, its push-back at the end of the press."""
    if tl.segments[inst.segment].name == "stroke":
        return -_bite(defaults, "scoop_drag_n", "zero") * _heading(choice)
    if inst.pushing:
        return cs.DM([0.0, 0.0, _bite(defaults, "fork_press_force_n", "zero")])
    return cs.DM.zeros(3)


# --- the rules --------------------------------------------------------------------------------

def _check_kind(sym: SymModel, tl: Timeline) -> None:
    if sym.utensil_kind != tl.kind:
        raise ValueError(f"the timeline is for a {tl.kind} but the model holds a {sym.utensil_kind}")


def _rules(sym: SymModel, tl: Timeline, inst: _Instant, s, q, choice, p, defaults: dict,
           *, collisions: bool = True) -> list[tuple[str, str, str, cs.SX]]:
    """Every rule at an instant of kind ``inst``, ``s`` along the stroke or press. Written once, here."""
    seg = tl.segments[inst.segment]
    fields = sym.unpack(p)
    tip, axes = sym.working_point(q, p)
    out: list[tuple[str, str, str, cs.SX]] = []

    if inst.start or inst.end:
        centre = fields["dish_centre"]
        above = cs.vertcat(centre[0], centre[1], fields["rim_z"] + _bite(defaults, "clearance_cm", "zero") / 100.0)
        tolerance = _bite(defaults, "position_tolerance_mm") / 1000.0
        out += [(name, "task", "working_end", _distance(tip, above, tolerance))
                for name, here in (("start", inst.start), ("end", inst.end)) if here]

    if inst.on_path and tl.kind == "spoon":
        position, target = _scoop_path(tl.style, s, choice, fields["dish_centre"], defaults)
        out.append(("stroke_position", "task", "working_end",
                    _distance(tip, position, _bite(defaults, "stroke_position_tolerance_mm") / 1000.0)))
        out.append(("stroke_tilt", "task", "utensil",
                    _turn(axes, target, math.radians(_angle_tolerance(defaults, "scoop_tilt_tolerance_deg")))))
    elif inst.on_path:
        position = _press_path(s, fields["dish_centre"], defaults)
        out.append(("press_position", "task", "working_end",
                    _distance(tip, position, _bite(defaults, "press_position_tolerance_mm") / 1000.0)))
        press = cs.mtimes(axes, cs.DM(sym.press_direction))      # press_direction is in the working end's axes
        out.append(("press_direction", "task", "utensil",
                    _angle(press, -_UP, math.radians(_angle_tolerance(defaults, "fork_press_tolerance_deg")))))

    if seg.up_tolerance_deg is not None:
        out.append(("up", "task", "utensil", _angle(axes[:, 2], _UP, math.radians(seg.up_tolerance_deg))))

    if inst.mouth_end:
        mouth, forward = sym.mouth(q)
        out.append(("mouth_position", "task", "working_end",
                    _distance(tip, mouth, _bite(defaults, "position_tolerance_mm") / 1000.0)))
        out.append(("mouth_cone", "task", "utensil",
                    _angle(forward, -axes[:, 0], math.radians(_angle_tolerance(defaults, "mouth_cone_half_angle_deg")))))

    torque = sym.holding_torque(q, p, _force(tl, inst, choice, defaults), seg.food_on)
    for i, joint in enumerate(JOINTS):
        if sym.free[i]:
            out.append(("strength_pos", "strength", joint, torque[i] / float(sym.cap_pos[i]) - 1.0))
            out.append(("strength_neg", "strength", joint, -torque[i] / float(sym.cap_neg[i]) - 1.0))

    if collisions:
        margin = fields["collision_margin_m"]
        out += [("collision", "collision", f"{a}-{b}", _collision(margin, sym.clearance(q, p, (a, b))))
                for a, b in seg.pairs]
    return out


def rule_expressions(sym: SymModel, tl: Timeline, t: float, q: cs.SX, choice: cs.SX, p: cs.SX,
                     defaults: dict) -> list[tuple[str, str, str, cs.SX]]:
    """Every rule that holds at ``t``, as ``(name, group, subject, value)`` with ``value`` an expression of q, choice, p.

    Strength gives two values per free joint, ``strength_pos`` and ``strength_neg``.
    """
    _check_kind(sym, tl)
    inst, s = _instant(tl, t, defaults)
    return _rules(sym, tl, inst, s, q, choice, p, defaults)


def choice_expressions(sym: SymModel, choice: cs.SX, p: cs.SX, defaults: dict) -> list[tuple[str, str, str, cs.SX]]:
    """The rules on the scoop choice alone: the whole stroke stays inside the dish's floor."""
    L = _bite(defaults, "scoop_stroke_cm") / 100.0
    r = sym.unpack(p)["inner_radius"] - _bite(defaults, "scoop_edge_margin_cm", "zero") / 100.0 - L / 2
    return [("in_dish", "task", "stroke", (choice[1] ** 2 + choice[2] ** 2 - r**2) / r**2)]


# --- the same rules at numbers ----------------------------------------------------------------

@dataclass(frozen=True)
class _Compiled:
    labels: tuple[tuple[str, str, str], ...]     # every rule but the collisions
    values: cs.Function                          # (s, q, choice, p) -> those rules
    pairs: tuple[tuple[str, str], ...]


def _compiled(sym: SymModel, tl: Timeline, inst: _Instant, defaults: dict) -> _Compiled:
    """The rules of one kind of instant as a function, built once per timeline and remembered on ``sym``."""
    key = ("bite.rules", tl, inst, _bite_key(defaults))
    if key not in sym.derived:
        s, q = cs.SX.sym("s"), cs.SX.sym("q", len(JOINTS))
        choice, p = cs.SX.sym("choice", 3), cs.SX.sym("p", Params.N)
        rules = _rules(sym, tl, inst, s, q, choice, p, defaults, collisions=False)
        fn = cs.Function("bite_rules", [s, q, choice, p], [cs.vertcat(*[r[3] for r in rules])])
        sym.derived[key] = _Compiled(tuple(r[:3] for r in rules), fn, tl.segments[inst.segment].pairs)
    return sym.derived[key]


def _collision_function(sym: SymModel, tl: Timeline, inst: _Instant, defaults: dict) -> cs.Function:
    """The collision rules of one kind of instant from the symbolic clearances, as a function of (q, p)."""
    key = ("bite.collisions", tl, inst.segment)
    if key not in sym.derived:
        q, p = cs.SX.sym("q", len(JOINTS)), cs.SX.sym("p", Params.N)
        rules = [r for r in _rules(sym, tl, inst, 0.0, q, cs.DM.zeros(3), p, defaults) if r[1] == "collision"]
        sym.derived[key] = cs.Function("bite_collisions", [q, p], [cs.vertcat(*[r[3] for r in rules])])
    return sym.derived[key]


def _setup(sim: SimModel, tl: Timeline, defaults: dict) -> tuple[SymModel, np.ndarray]:
    sym = sym_of(sim, defaults)
    _check_kind(sym, tl)
    return sym, params_of(sim, defaults).vector()


def rule_values(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, q: np.ndarray, defaults: dict,
                *, exact_collisions: bool = True) -> list[ConstraintValue]:
    """Every rule that holds at ``t`` for posture ``q``, at or below 0 when met.

    The segment's own rules (up, strength with its food and force,
    collisions) follow ``segment_at``, so an instant on a boundary takes the
    earlier segment's. The path rules of the stroke or press
    (``stroke_position``, ``stroke_tilt``, ``press_position``,
    ``press_direction``) apply on the closed interval of their segment, its
    first instant included.

    Strength is one value per free joint, the larger of its two directions.
    Collision values come from MuJoCo's exact distances, or with
    ``exact_collisions=False`` from the symbolic clearances.
    """
    sym, p = _setup(sim, tl, defaults)
    inst, s = _instant(tl, t, defaults)
    q = np.asarray(q, dtype=float)
    compiled = _compiled(sym, tl, inst, defaults)
    values = compiled.values(s, q, choice.vector(), p).full().ravel()
    out, strength = [], {}
    for (name, group, subject), value in zip(compiled.labels, values):
        if group == "strength":
            old, value = strength.get(subject, -math.inf), float(value)
            strength[subject] = value if value > old or math.isnan(value) else old    # max(), keeping a NaN
        else:
            out.append(ConstraintValue(name, group, subject, float(value)))
    out += [ConstraintValue("strength", "strength", joint, value) for joint, value in strength.items()]
    if exact_collisions:
        margin = params_of(sim, defaults).collision_margin_m
        collisions = [_collision(margin, d) for d in sim.distances(q, compiled.pairs)]
    else:
        collisions = _collision_function(sym, tl, inst, defaults)(q, p).full().ravel()
    out += [ConstraintValue("collision", "collision", f"{a}-{b}", float(v))
            for (a, b), v in zip(compiled.pairs, collisions)]
    return out


def choice_values(sim: SimModel, choice: ScoopChoice, defaults: dict) -> list[ConstraintValue]:
    """The rules on the scoop choice alone, at numbers."""
    sym = sym_of(sim, defaults)
    rules = choice_expressions(sym, cs.DM(choice.vector()), cs.DM(params_of(sim, defaults).vector()), defaults)
    return [ConstraintValue(name, group, subject, float(value)) for name, group, subject, value in rules]


def scoop_target(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float,
                 defaults: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """World position of the working end and the 3x3 axes the utensil must have at ``t``; None outside the stroke."""
    if tl.kind != "spoon":
        raise ValueError(f"a {tl.kind} has no scoop stroke")
    sym, p = _setup(sim, tl, defaults)
    inst, s = _instant(tl, t, defaults)
    if not inst.on_path:
        return None
    position, axes = _scoop_path(tl.style, s, cs.DM(choice.vector()), sym.unpack(cs.DM(p))["dish_centre"], defaults)
    return np.asarray(position).ravel(), np.asarray(axes)


def press_target(sim: SimModel, tl: Timeline, t: float, defaults: dict) -> np.ndarray | None:
    """World position of the fork's working end at ``t``; None outside the press."""
    if tl.kind != "fork":
        raise ValueError(f"a {tl.kind} has no press")
    sym, p = _setup(sim, tl, defaults)
    inst, s = _instant(tl, t, defaults)
    if not inst.on_path:
        return None
    return np.asarray(_press_path(s, sym.unpack(cs.DM(p))["dish_centre"], defaults)).ravel()


def external_force(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, defaults: dict) -> np.ndarray:
    """World force (N) on the working end at ``t``."""
    _setup(sim, tl, defaults)
    inst, _ = _instant(tl, t, defaults)
    return np.asarray(_force(tl, inst, cs.DM(choice.vector()), defaults), dtype=float).ravel()
