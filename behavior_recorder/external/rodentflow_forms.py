# -*- coding: utf-8 -*-
"""Task parameter metadata, ported from RodentFlow-Windows AssayForms.cs.

The RodentFlow engine owns the complete AnalysisParams object but the catalogue
does not describe the rows: labels, units, ranges, integer typing and the
conditions under which a row appears are hard-coded in the Windows app's
``src/RodentFlow.Core/Setup/AssayForms.cs``. This module is a direct English
port of that table so the Record calibration editor can match the official app.

Rows never hold defaults: the engine's ``rf_default_setup`` response is the
source of truth (except ``cornerFraction``, which is optional and falls back to
0.25).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

RowKind = str
NUMBER = "number"
PERCENT = "percent"
CHOICE = "choice"
TOGGLE = "toggle"
ONSETS_KIND = "onsets"
NOTE_KIND = "note"


@dataclass(frozen=True)
class ChoiceOption:
    value: Any
    label: str


@dataclass
class FormRow:
    kind: RowKind
    key: str = ""
    label: str = ""
    unit: str = ""
    minimum: float = 0.0
    maximum: float = 0.0
    integer: bool = False
    step: float = 0.0
    options: Tuple[ChoiceOption, ...] = ()
    help: str = ""
    fallback: Optional[float] = None
    keys: Tuple[str, ...] = ()
    get_toggle: Optional[Callable[[Dict[str, Any]], bool]] = None
    set_toggle: Optional[Callable[[Dict[str, Any], bool], None]] = None
    title_for: Optional[Callable[["FormContext"], str]] = None
    visible_when: Optional[Callable[["FormContext"], bool]] = None

    def all_keys(self) -> List[str]:
        keys = list(self.keys)
        if self.key:
            keys.insert(0, self.key)
        return list(dict.fromkeys(keys))

    def visible(self, context: "FormContext") -> bool:
        return self.visible_when is None or bool(self.visible_when(context))

    def title(self, context: "FormContext") -> str:
        if self.title_for is not None:
            return self.title_for(context)
        if self.unit:
            return "{} ({})".format(self.label, self.unit)
        return self.label


@dataclass
class FormGroup:
    rows: List[FormRow] = field(default_factory=list)
    title: str = ""
    folded: bool = False


@dataclass
class FormContext:
    phase: str
    params: Dict[str, Any]


def N(key: str, label: str, unit: str, minimum: float, maximum: float,
      help: str = "", integer: bool = False) -> FormRow:
    return FormRow(NUMBER, key=key, label=label, unit=unit,
                   minimum=minimum, maximum=maximum, help=help,
                   integer=integer)


def P(key: str, label: str, minimum: float, maximum: float) -> FormRow:
    return FormRow(PERCENT, key=key, label=label, minimum=minimum,
                   maximum=maximum, step=0.01)


def C(key: str, label: str, *options: Tuple[Any, str]) -> FormRow:
    return FormRow(CHOICE, key=key, label=label,
                   options=tuple(ChoiceOption(value, text)
                                 for value, text in options))


def T(key: str, label: str,
      keys: Sequence[str] = (),
      get_toggle: Optional[Callable[[Dict[str, Any]], bool]] = None,
      set_toggle: Optional[Callable[[Dict[str, Any], bool], None]] = None
      ) -> FormRow:
    return FormRow(TOGGLE, key=key, label=label, keys=tuple(keys),
                   get_toggle=get_toggle, set_toggle=set_toggle)


def ONSETS(key: str, label: str, hint: str) -> FormRow:
    return FormRow(ONSETS_KIND, key=key, label=label, help=hint)


def NOTE(text: str) -> FormRow:
    return FormRow(NOTE_KIND, label=text)


def ROWS(*rows: FormRow) -> FormGroup:
    return FormGroup(list(rows))


def HEADING(title: str, *rows: FormRow) -> FormGroup:
    return FormGroup(list(rows), title=title, folded=False)


def FOLD(title: str, *rows: FormRow) -> FormGroup:
    return FormGroup(list(rows), title=title, folded=True)


def IS(context: FormContext, key: str, value: Any) -> bool:
    return ParamValues.text(context.params, key) == str(value)


def ON(context: FormContext, key: str) -> bool:
    return ParamValues.flag(context.params, key) is True


def FREEZE(title: str, when: Optional[Callable[[FormContext], bool]] = None
           ) -> FormGroup:
    rows = [
        N("freezeSpeed", "Movement threshold", "cm/s", 0.1, 10,
          help="Core keypoint displacement below this speed in a 0.5 s window "
               "counts as immobility."),
        N("freezeMin", "Minimum duration", "s", 0, 10),
    ]
    if when is not None:
        for row in rows:
            row.visible_when = when
    return HEADING(title, *rows)


def ENTRY_RULE() -> FormRow:
    return C("entryRule", "Arm-entry criterion",
             ("full", "Body center + tail base"),
             ("body", "Body center"),
             ("nose", "Nose"))


HUNGER_KEYS = ("nsfHomeCageFood", "nsfWeightBefore", "nsfWeightTest")


def hunger_on(params: Dict[str, Any]) -> bool:
    food = ParamValues.number(params, "nsfHomeCageFood")
    before = ParamValues.number(params, "nsfWeightBefore")
    test = ParamValues.number(params, "nsfWeightTest")
    return ((food if food is not None else -1) >= 0 or
            (before if before is not None else -1) > 0 or
            (test if test is not None else -1) > 0)


def set_hunger(params: Dict[str, Any], on: bool) -> None:
    for key in HUNGER_KEYS:
        value = ParamValues.number(params, key)
        value = -1 if value is None else value
        if on and value < 0:
            ParamValues.set_number(params, key, 0, integer=False)
        if not on:
            ParamValues.set_number(params, key, -1, integer=False)


class ParamValues:
    """Read/write the engine's JSON parameter object with its exact types."""

    @staticmethod
    def number(params: Dict[str, Any], key: str) -> Optional[float]:
        value = params.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    @staticmethod
    def text(params: Dict[str, Any], key: str) -> Optional[str]:
        value = params.get(key)
        return None if value is None else str(value)

    @staticmethod
    def flag(params: Dict[str, Any], key: str) -> Optional[bool]:
        value = params.get(key)
        return value if isinstance(value, bool) else None

    @staticmethod
    def set_number(params: Dict[str, Any], key: str, value: float,
                   integer: bool = False) -> None:
        params[key] = int(round(float(value))) if integer else float(value)

    @staticmethod
    def set_choice(params: Dict[str, Any], key: str, value: Any) -> None:
        params[key] = value

    @staticmethod
    def onsets(params: Dict[str, Any], key: str) -> List[float]:
        value = params.get(key)
        if not isinstance(value, list):
            return []
        return [float(item) for item in value
                if isinstance(item, (int, float)) and not isinstance(item, bool)]

    @staticmethod
    def set_onsets(params: Dict[str, Any], key: str,
                   values: Sequence[float]) -> None:
        params[key] = [float(value) for value in values]

    @staticmethod
    def parse_onsets(text: str) -> Tuple[List[float], Optional[str]]:
        pieces = [piece for piece in text.replace(";", ",")
                  .replace("\t", ",").replace("\n", ",")
                  .replace("\r", ",").replace(" ", ",").split(",")
                  if piece.strip()]
        values = []
        for piece in pieces:
            try:
                value = float(piece)
            except ValueError:
                return [], piece
            if not value >= 0 or value != value or value == float("inf"):
                return [], piece
            values.append(value)
        values.sort()
        return values, None

    @staticmethod
    def _same(left: Any, right: Any) -> bool:
        if isinstance(left, bool) or isinstance(right, bool):
            return left is right
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if left == right:
                return True
            scale = max(abs(float(left)), abs(float(right)), 1.0)
            return abs(float(left) - float(right)) <= 1e-9 * scale
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(
                ParamValues._same(a, b) for a, b in zip(left, right))
        return left == right

    @staticmethod
    def differences(sent: Dict[str, Any], read: Dict[str, Any]) -> List[str]:
        """Keys whose sent value did not survive the engine's decode."""
        result = []
        for key, value in sent.items():
            if key not in read or not ParamValues._same(value, read[key]):
                result.append(key)
        return result


def _rows(*rows: FormRow) -> List[FormGroup]:
    return [ROWS(*rows)]


TASK_FORMS: Dict[str, List[FormGroup]] = {
    "open_field": [
        ROWS(
            P("centerFraction", "Center zone size (fraction of side)", 0.2, 0.8),
            FormRow(PERCENT, key="cornerFraction",
                    label="Corner zone size (fraction of shorter side)",
                    minimum=0.1, maximum=0.4, step=0.01, fallback=0.25),
            NOTE("Four squares in the corners, sized by the arena's shorter "
                 "side; 25% (default) are the corner squares of a 4 × 4 grid. "
                 "Rectangular arenas only."),
        ),
        FREEZE("Immobility criterion"),
    ],
    "spatial_exploration": _rows(
        N("spatialBin", "Occupancy-map bin size", "cm", 0.5, 20),
        N("coverageMinTime", "Minimum dwell time for coverage", "s", 0, 10),
        N("moveSpeed", "Movement speed threshold", "cm/s", 0, 50),
    ),
    "head_direction": _rows(
        C("hdReference", "0° reference",
          ("image", "Arena right"), ("cue", "Cue card Q")),
        C("hdBinDeg", "Direction bin size",
          (3.0, "3°"), (6.0, "6°"), (10.0, "10°"), (15.0, "15°")),
        N("hdMinBinTime", "Minimum dwell time for coverage", "s", 0, 30),
    ),
    "three_chamber": [
        ROWS(
            FormRow(CHOICE, key="stimSide", label="Cup with stranger mouse",
                    options=(ChoiceOption("L", "Left cup L"),
                             ChoiceOption("R", "Right cup R")),
                    title_for=lambda c: {
                        "Social novelty": "Cup with novel stranger",
                        "Habituation": "Reference cup (index numerator)",
                    }.get(c.phase, "Cup with stranger mouse")),
            N("cupRadius", "Cup radius", "cm", 1, 20),
            N("exploreMargin", "Investigation distance (from cup edge)", "cm", 0, 10),
            N("headTolerance", "Head-direction tolerance", "°", 5, 180),
            P("centerChamberFraction",
              "Center-chamber width (fraction of total)", 0.1, 0.8),
            NOTE("You can also drag the two center-chamber boundaries "
                 "(purple L/R handles) independently."),
        ),
    ],
    "social_interaction": _rows(
        C("enclosureWall", "Enclosure wall (image orientation)",
          ("top", "Top"), ("bottom", "Bottom"),
          ("left", "Left"), ("right", "Right")),
        N("izWidth", "Interaction-zone width (along wall)", "cm", 1, 100),
        N("izDepth", "Interaction-zone depth (from wall)", "cm", 1, 100),
        N("enclosureWidth", "Enclosure width", "cm", 1, 50),
        N("enclosureDepth", "Enclosure depth", "cm", 1, 50),
        N("cornerSize", "Corner-zone side length", "cm", 1, 50),
    ),
    "resident_intruder": [
        ROWS(
            C("riResident", "Resident",
              ("auto", "Auto"), ("A", "A"), ("B", "B")),
            N("riIntruderEntry", "Intruder introduction (0 = auto)", "s", 0, 36000),
            N("riDuration", "Test duration (0 = to the end)", "s", 0, 36000),
        ),
        FOLD("Thresholds (in body lengths, BL)",
             N("riCloseDist", "Close distance", "BL", 0.3, 3),
             N("riFightSpeed", "Attack relative speed", "BL/s", 0.3, 10),
             N("riFightTurn", "Attack body-axis rotation", "°/s", 50, 2000),
             N("riFightMin", "Attack minimum duration", "s", 0.1, 5),
             N("riClinchMin", "Clinch minimum duration", "s", 0.2, 10),
             N("riChaseSpeed", "Chase speed", "BL/s", 0.5, 15),
             N("riChaseMin", "Chase minimum duration", "s", 0.1, 5),
             N("riKeepDownMin", "Keep-down minimum duration", "s", 0.2, 20),
             N("riMountMin", "Mounting minimum duration", "s", 0.2, 20),
             N("riThreatMin", "Lateral threat minimum duration", "s", 0.1, 5),
             N("riUprightRatio", "Upright: neck-tail shortened to", "×", 0.3, 0.95),
             N("riSniffDist", "Sniffing distance", "BL", 0.1, 1)),
    ],
    "group_behavior": [
        ROWS(N("groupContactBL", "Contact distance", "BL", 0.1, 1)),
        FOLD("Approach-avoid criteria (body lengths)",
             N("groupApproachSpeed", "Minimum speed", "BL/s", 0.1, 5),
             N("groupApproachDist", "Maximum distance", "BL", 0.5, 6),
             N("groupApproachMin", "Minimum duration", "s", 0.1, 3),
             N("groupChaseSpeed", "Chase speed", "BL/s", 0.5, 10)),
    ],
    "dyadic_social": [
        ROWS(
            N("noseNoseDist", "Nose-to-nose distance", "cm", 0.5, 10),
            N("anogenitalDist", "Nose-to-tail-base (anogenital) distance", "cm", 0.5, 10),
            N("bodySniffDist", "Nose-to-body distance", "cm", 0.5, 10),
            N("proximityDist", "Proximity (body center)", "cm", 1, 50),
        ),
        FOLD("Following criteria",
             N("followDist", "Maximum distance", "cm", 1, 60),
             N("followSpeed", "Minimum speed", "cm/s", 0, 50),
             N("followAngle", "Orientation tolerance", "°", 5, 90),
             N("followMin", "Minimum duration", "s", 0, 10)),
    ],
    "elevated_plus_maze": [
        ROWS(
            C("openAxis", "Open-arm axis",
              ("NS", "N-S (top/bottom)"), ("EW", "E-W (left/right)")),
            ENTRY_RULE(),
        ),
        FOLD("Head dips and stretch-attend posture",
             N("headDipReach", "Head-dip reach (past arm edge)", "cm", 1, 20),
             N("headDipMin", "Minimum head-dip duration", "s", 0, 3),
             N("sapElongation", "SAP body elongation factor", "×", 1.05, 2),
             N("sapSpeed", "Maximum SAP speed", "cm/s", 0, 30),
             N("sapMin", "Minimum SAP duration", "s", 0, 5)),
    ],
    "elevated_zero_maze": [
        ROWS(C("entryRule", "Segment-entry criterion",
               ("full", "Body center + tail base"), ("body", "Body center"))),
        FOLD("Head dips, peeks and stretch-attend posture",
             N("ezmDipBeyond", "Head dip: nose past the edge by at least", "cm", 0, 5),
             N("headDipMin", "Minimum head-dip duration", "s", 0, 3),
             N("pokeMin", "Minimum closed-segment peek", "s", 0, 3),
             N("sapElongation", "SAP body elongation factor", "×", 1.05, 2),
             N("sapSpeed", "Maximum SAP speed", "cm/s", 0, 30),
             N("sapMin", "Minimum SAP duration", "s", 0, 5)),
        ROWS(NOTE("Enter the outer diameter and the track width under Arena "
                  "dimensions; put the O handle on the middle of an open segment.")),
    ],
    "light_dark_box": _rows(
        C("lightOnLeft", "Light compartment location",
          (True, "Left side"), (False, "Right side")),
        P("lightFraction", "Light-side fraction of chamber length", 0.2, 0.8),
        N("pokeMin", "Minimum head-dip duration", "s", 0, 3),
    ),
    "novelty_suppressed_feeding": [
        ROWS(
            NOTE("Confirm the first bite yourself: enter its video time, or "
                 "tick no feeding."),
            T("nsfNoFeeding", "No feeding before the cut-off",
              keys=("nsfNoFeeding", "nsfFeedingTime"),
              get_toggle=lambda p: ParamValues.flag(p, "nsfNoFeeding") is True,
              set_toggle=lambda p, on: (
                  p.__setitem__("nsfNoFeeding", bool(on)),
                  on and ParamValues.set_number(p, "nsfFeedingTime", -1))),
            FormRow(NUMBER, key="nsfFeedingTime",
                    label="First bite at (video time; -1 = not confirmed)",
                    unit="s", minimum=-1, maximum=360000,
                    visible_when=lambda c: not ON(c, "nsfNoFeeding")),
            N("nsfFoodRadius", "Food zone radius", "cm", 0.5, 15),
            P("centerFraction", "Center zone size (fraction of side)", 0.2, 0.8),
        ),
        FOLD("Candidate feeding",
             N("nsfStillSpeed", "Maximum body-center speed", "cm/s", 0, 20),
             N("nsfStillMin", "Minimum duration", "s", 0, 30)),
        ROWS(
            T("", "Hunger control", keys=HUNGER_KEYS,
              get_toggle=hunger_on, set_toggle=set_hunger),
            FormRow(NUMBER, key="nsfHomeCageFood", label="Home-cage food in 5 min",
                    unit="g", minimum=0, maximum=10,
                    visible_when=lambda c: hunger_on(c.params)),
            FormRow(NUMBER, key="nsfWeightBefore", label="Weight before the fast",
                    unit="g", minimum=0, maximum=100,
                    visible_when=lambda c: hunger_on(c.params)),
            FormRow(NUMBER, key="nsfWeightTest", label="Weight on the test day",
                    unit="g", minimum=0, maximum=100,
                    visible_when=lambda c: hunger_on(c.params)),
            NOTE("Set the analysis start to the moment the mouse is placed in "
                 "the arena, and the length to the cut-off (typically 600 s)."),
        ),
    ],
    "novel_object_recognition": _rows(
        FormRow(CHOICE, key="novelObject", label="Novel object",
                options=(ChoiceOption("A", "A"), ChoiceOption("B", "B")),
                visible_when=lambda c: c.phase != "Training"),
        N("objectRadius", "Object radius", "cm", 0.5, 20),
        N("exploreMargin", "Investigation radius beyond object edge", "cm", 0, 10),
        N("headTolerance", "Head-direction tolerance", "°", 5, 180),
    ),
    "barnes_maze": _rows(
        N("holeCount", "Number of holes", "items", 4, 60, integer=True),
        N("holeRadius", "Hole radius", "cm", 0.5, 10),
        N("pokeMargin", "Hole investigation margin", "cm", 0, 5),
        N("holePokeMin", "Minimum hole-probe duration", "s", 0, 2),
    ),
    "morris_water_maze": [
        ROWS(
            N("mwmPlatformDiameter", "Platform diameter", "cm", 2, 40),
            FormRow(NUMBER, key="mwmPlatformMargin", label="Platform reach margin",
                    unit="cm", minimum=0, maximum=10,
                    visible_when=lambda c: c.phase != "Probe"),
            FormRow(NUMBER, key="mwmEscapeStay", label="Time on the platform",
                    unit="s", minimum=0, maximum=10,
                    visible_when=lambda c: c.phase != "Probe"),
            FormRow(NUMBER, key="mwmCorridor", label="Directed-search corridor",
                    unit="°", minimum=10, maximum=120,
                    visible_when=lambda c: c.phase != "Probe"),
            N("mwmZoneRadius", "Platform zone radius", "cm", 2, 40),
            N("mwmWallZone", "Wall (thigmotaxis) zone width", "cm", 1, 30),
            N("mwmFloatSpeed", "Floating speed threshold", "cm/s", 0, 10),
            N("mwmFloatMin", "Minimum floating duration", "s", 0, 10),
            NOTE("Set the analysis start to the moment the mouse enters the "
                 "water, and the length to the maximum trial time (e.g. 60 s)."),
        ),
    ],
    "passive_avoidance": _rows(
        C("lightOnLeft", "Light compartment",
          (True, "Left"), (False, "Right")),
        P("lightFraction", "Light compartment share", 0.2, 0.8),
        ENTRY_RULE(),
        N("pokeMin", "Minimum reverse probe", "s", 0, 3),
        NOTE("Set the analysis start to the moment the mouse is placed in the "
             "light side, and the length to the cut-off (typically 300 s)."),
    ),
    "place_preference": _rows(
        C("ppPairedSide", "Paired / stimulated side",
          ("L", "Left"), ("R", "Right")),
        P("ppSplit", "Divider position (from the left)", 0.2, 0.8),
        T("ppMiddle", "Middle zone"),
        FormRow(PERCENT, key="ppMiddleFraction",
                label="Middle zone width (of the length)",
                minimum=0.05, maximum=0.6, step=0.01,
                visible_when=lambda c: ON(c, "ppMiddle")),
        C("ppRule", "Side change needs",
          ("body", "Body center"), ("full", "Body center + tail base")),
    ),
    "y_maze": _rows(ENTRY_RULE()),
    "t_maze_vte": _rows(
        N("choiceRadiusFactor", "Choice-point radius (× arm width)", "×", 0.5, 3),
        N("vteZ", "VTE zIdPhi threshold", "", -2, 5),
    ),
    "fear_conditioning": [
        ROWS(
            ONSETS("csOnsets", "CS onset times",
                   "Seconds since video start, comma-separated, e.g., 180, 260, 340"),
            N("csDuration", "CS duration", "s", 1, 600),
        ),
        FREEZE("Freezing detection"),
        ROWS(C("timeBin", "Plot bin size",
               (20.0, "20 s"), (30.0, "30 s"), (60.0, "1 min"), (120.0, "2 min"))),
    ],
    "looming_escape": [
        ROWS(
            ONSETS("stimOnsets", "Stimulus onset times",
                   "Seconds since video start, separated by commas"),
            N("shelterRadius", "Shelter radius", "cm", 1, 40),
        ),
        FOLD("Response detection",
             N("flightFactor", "Speed multiplier (× baseline)", "×", 1, 20),
             N("flightMinSpeed", "Minimum escape speed", "cm/s", 1, 100),
             N("escapeWindow", "Response window", "s", 1, 60),
             N("baselineWindow", "Baseline window", "s", 1, 60)),
        ROWS(
            C("loomFreezeRule", "Freezing defined by",
              ("motion", "Motion index"), ("speed", "Body speed")),
            FormRow(NUMBER, key="loomFreezeSpeed", label="Speed below",
                    unit="cm/s", minimum=0.1, maximum=20,
                    visible_when=lambda c: IS(c, "loomFreezeRule", "speed")),
            FormRow(NUMBER, key="loomFreezeMin", label="Minimum duration",
                    unit="s", minimum=0, maximum=10,
                    visible_when=lambda c: IS(c, "loomFreezeRule", "speed")),
        ),
        FREEZE("Freezing detection",
               when=lambda c: not IS(c, "loomFreezeRule", "speed")),
        ROWS(
            T("loomThreat", "Threat zone (T handle)"),
            FormRow(NUMBER, key="loomThreatRadius", label="Threat-zone radius",
                    unit="cm", minimum=1, maximum=40,
                    visible_when=lambda c: ON(c, "loomThreat")),
        ),
    ],
    "platform_avoidance": [
        ROWS(
            N("pmaPlatformWidth", "Platform width", "cm", 2, 60),
            N("pmaPlatformHeight", "Platform height", "cm", 2, 60),
            C("pmaRule", "On the platform when",
              ("body", "Body center"), ("front", "Nose + neck"),
              ("full", "Body + tail base")),
            T("pmaReward", "Reward-port zone (R handle)"),
            FormRow(NUMBER, key="pmaRewardRadius", label="Reward-port radius",
                    unit="cm", minimum=0.5, maximum=15,
                    visible_when=lambda c: ON(c, "pmaReward")),
        ),
        FREEZE("Freezing detection"),
        ROWS(NOTE("Tones, shocks and rewards are logged by their own devices. "
                  "Use the device's tone times to cut each trial.")),
    ],
    "step_down": [
        ROWS(
            N("sdPlatformWidth", "Platform width", "cm", 2, 40),
            N("sdPlatformHeight", "Platform height", "cm", 2, 40),
            C("sdRule", "Stepped down when off",
              ("full", "Body + tail base"), ("body", "Body center")),
            N("sdDipMin", "Minimum edge head dip", "s", 0, 3),
        ),
        FREEZE("Freezing on the platform"),
        ROWS(NOTE("Set the analysis start to the moment the mouse is placed on "
                  "the platform, and the length to the cut-off (typically 180 or 300 s).")),
    ],
    "visual_cliff": _rows(
        C("vcDeepSide", "Deep side", ("L", "Left"), ("R", "Right")),
        P("vcSplit", "Center board position (from the left)", 0.2, 0.8),
        P("vcCenterFraction", "Center board width (of the length)", 0.02, 0.6),
        C("vcRule", "Side change needs",
          ("full", "Body + tail base"), ("body", "Body center")),
        N("vcEarly", "Early window", "s", 10, 3600),
        N("vcDipMin", "Minimum edge head dip", "s", 0, 3),
        NOTE("Set the analysis start to the moment the mouse is placed on the "
             "center board."),
    ),
    "marble_burying": [
        ROWS(
            NOTE("Reading marbles from video is not available on Windows yet; "
                 "buried-marble count is not available."),
            N("mbRows", "Rows of marbles", "", 1, 12, integer=True),
            N("mbCols", "Columns of marbles", "", 1, 12, integer=True),
            N("mbDiameter", "Marble diameter", "cm", 0.5, 4),
            N("mbThreshold", "Buried when covered ≥", "", 0.1, 1,
              help="Covered fraction of the marble's top-view visible area (0-1)."),
        ),
        FOLD("Reading the marbles",
             N("mbSampleInterval", "Sampling interval", "s", 0.2, 5),
             N("mbLeaveWait", "Wait after the mouse leaves", "s", 0, 10),
             N("mbApproach", "Approach distance (from the edge)", "cm", 0, 5)),
        ROWS(NOTE("Set the analysis start to the moment the mouse is put in, "
                  "and the length to the test length (typically 30 min).")),
    ],
    "rotation": _rows(
        C("lesionSide", "Lesion side",
          ("none", "Not set"), ("left", "Left side"), ("right", "Right side")),
        T("cameraBelow", "Recorded from below (mirrored image)"),
        C("rotationBin", "Time bins",
          (60.0, "1 min"), (300.0, "5 min"), (600.0, "10 min")),
    ),
    "pose_only": _rows(NOTE("Pose-only export has no assay-specific parameters.")),
}

WINDOW_HELP: Dict[str, str] = {
    "social_interaction": "Golden 2011 standard: 150 s",
    "elevated_plus_maze": "Typical: 5 min (300 s)",
    "y_maze": "Typical: 8 min (480 s)",
    "morris_water_maze": "Start at release into the water; length = maximum trial (typically 60 s)",
    "step_down": "Start when the mouse is placed on the platform; length = cut-off (180 or 300 s)",
    "visual_cliff": "Start when placed on the center board; typical: 5 min (300 s)",
    "marble_burying": "Start when put in; typical length: 30 min (1800 s)",
    "platform_avoidance": "Whole training/test session; cut trials with the tone times",
}


def common_rows(paradigm: str) -> List[FormGroup]:
    rows = [
        N("windowStart", "Analysis start", "s", 0, 1e18),
        N("windowLength", "Analysis duration (0 = to end)", "s", 0, 1e18),
        FormRow(NUMBER, key="kpConf", label="Keypoint confidence threshold",
                minimum=0.1, maximum=0.9, step=0.05),
        N("smoothing", "Smoothing window", "s", 0, 1,
          help="Moving average; 0 = no smoothing"),
        N("maxGap", "Maximum interpolation gap", "s", 0, 5),
    ]
    if paradigm not in ("fear_conditioning", "rotation"):
        options = (
            [(10.0, "10 s"), (15.0, "15 s"), (20.0, "20 s"), (30.0, "30 s")]
            if paradigm == "morris_water_maze"
            else [(30.0, "30 s"), (60.0, "1 min"),
                  (120.0, "2 min"), (300.0, "5 min")])
        rows.append(C("timeBin", "Time binning", *options))
    return [ROWS(*rows)]


def rows_for(paradigm: str) -> List[FormGroup]:
    return TASK_FORMS.get(paradigm, [])


def unknown_keys(paradigm: str, engine_params: Dict[str, Any]) -> List[str]:
    optional = {"cornerFraction"}
    keys = []
    for group in rows_for(paradigm) + common_rows(paradigm):
        for row in group.rows:
            keys.extend(row.all_keys())
    return [key for key in dict.fromkeys(keys)
            if key not in engine_params and key not in optional]
