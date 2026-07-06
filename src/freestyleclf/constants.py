from __future__ import annotations

PHASE_CLASSES: tuple[str, ...] = (
    "approach",
    "takeoff",
    "full_1",
    "full_2",
    "full_3",
    "landing",
    "other",
)

LABEL_DESCRIPTIONS: dict[str, str] = {
    "approach": "подготовка и вход в прыжок",
    "takeoff": "отталкивание",
    "full_1": "первая фаза полного вращения",
    "full_2": "вторая фаза полного вращения",
    "full_3": "третья фаза полного вращения",
    "landing": "раскрытие и приземление",
    "other": "кадры вне целевого элемента",
}

ELEMENT_CODE = "bFFF"
ELEMENT_NAME = "Back Full-Full-Full"
ATHLETE_NAME = "Drebenkov Igor"
