"""Qwen3-VL caption instructions.

Text only. The Captions sheet and ``/api/captioners`` can list these without
importing torch or downloading a checkpoint. The wording is Fizgig's
``krea2/caption_text.py`` task menu, including Custom.
"""
from __future__ import annotations

from dataclasses import dataclass

SUBJECT_RULE = (
    "Name the subject with the specific term that is visually apparent — 'a woman', 'a man', "
    "'a girl', 'a boy' — and not the vague 'a person'. Use 'a person' only when the image "
    "genuinely does not show enough to tell. "
)
NO_PREAMBLE_RULE = (
    "Begin directly with the subject. Never open with 'This image shows', 'The image depicts', "
    "'In this image', 'Here we see', 'The photo shows' or any similar preamble. "
)

CAPTION_INSTRUCTION = (
    "Write one factual training caption for this image as a single sentence, covering these in "
    "order: the subject and what they are doing; the camera viewpoint (e.g. 'viewed from behind', "
    "'side profile', 'close-up') and whether the face is visible; their pose; their clothing; the "
    "setting; the lighting. Use the same order and the same plain phrasing every time. "
    + SUBJECT_RULE + NO_PREAMBLE_RULE +
    "Name anything prominent a viewer would notice, especially anything unusual about the angle, "
    "the framing, or what is hidden or cropped. State only what is visible — no speculation, no "
    "proper names, no style or quality commentary."
)

DETAILED_CAPTION_INSTRUCTION = (
    "Write a detailed factual training caption for this image, 2-4 sentences. Cover: the subject "
    "and exactly how much of them is visible (state the camera viewpoint and explicitly whether "
    "the face is visible or hidden), their pose and body position, every visible clothing item "
    "with colors, hair style and color, any objects they hold or touch, anything partially "
    "blocking or cropping the subject, the lighting, and the background/setting with its main "
    "objects. " + SUBJECT_RULE + NO_PREAMBLE_RULE +
    "State only what is visible — no speculation, no names, no style commentary."
)

SHORT_CAPTION_INSTRUCTION = (
    "Write one short factual caption for this image — a single clause naming the subject, what "
    "they are doing, and the setting. " + SUBJECT_RULE + NO_PREAMBLE_RULE +
    "State only what is visible. No speculation, no names, no style commentary."
)

DETAILED_DESCRIPTION_INSTRUCTION = (
    "Describe this image in 2-3 factual sentences, starting with the subject: their pose and "
    "clothing, the camera viewpoint, the lighting, and the setting. "
    + SUBJECT_RULE + NO_PREAMBLE_RULE +
    "State only what is visible — no speculation, no names, no style commentary."
)

OBJECT_CAPTION_INSTRUCTION = (
    "Write one factual training caption for this image as a single sentence, covering these in "
    "order: the main subject by its specific plain name, with its shape, colors, materials and any "
    "text on it; how it is placed or what it is doing; the camera viewpoint and framing (e.g. "
    "'close-up', 'from above', 'partly cropped'); the setting; the lighting. Use the same order and "
    "the same plain phrasing every time. " + NO_PREAMBLE_RULE +
    "Name anything prominent a viewer would notice. State only what is visible — no speculation, no "
    "proper names, no style or quality commentary."
)

OBJECT_SHORT_CAPTION_INSTRUCTION = (
    "Write one short factual caption for this image — a single clause naming the main subject by "
    "its specific plain name, how it is placed or what it is doing, and the setting. " + NO_PREAMBLE_RULE +
    "State only what is visible. No speculation, no proper names, no style commentary."
)

OBJECT_DETAILED_DESCRIPTION_INSTRUCTION = (
    "Describe this image in 2-3 factual sentences, starting with the main subject by its specific "
    "plain name: its shape, colors and materials, how it is placed, the camera viewpoint, the "
    "lighting, and the setting. " + NO_PREAMBLE_RULE +
    "State only what is visible — no speculation, no proper names, no style commentary."
)

OBJECT_EXHAUSTIVE_CAPTION_INSTRUCTION = (
    "Write a detailed factual training caption for this image, 2-4 sentences. Cover: the main "
    "subject by its specific plain name and exactly how much of it is visible (state the camera "
    "viewpoint and whether any part is cropped or hidden), its shape and proportions, every visible "
    "color, material and surface finish, any text, logos or markings on it, how it is placed or "
    "held, anything touching or blocking it, the lighting and any reflections, and the "
    "background/setting with its main objects. " + NO_PREAMBLE_RULE +
    "State only what is visible — no speculation, no style commentary."
)

CONCEPT_CAPTION_INSTRUCTION = (
    "Every image in this set shows {concept}. Write one factual training caption for this image as a "
    "single sentence. Begin with '{concept}', in exactly those words, and never describe it any other "
    "way; then describe everything else in order: the subject and what it looks like, the setting, the "
    "camera viewpoint and framing, the lighting. Use the same order and the same plain phrasing every "
    "time. Never open with 'This image shows', 'The image depicts' or any similar preamble. "
    "State only what is visible — no speculation, no proper names, no style or quality commentary."
)

STYLE_CAPTION_INSTRUCTION = (
    "Describe the image with zero references to the image style, just the factual contents of "
    "what is depicted."
)

CUSTOM_LABEL = "Custom…"


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    instruction: str
    tokens: int


PROFILES: tuple[Profile, ...] = (
    Profile("training", "Training caption (person or character)", CAPTION_INSTRUCTION, 120),
    Profile("object", "Training caption (object or product)", OBJECT_CAPTION_INSTRUCTION, 120),
    Profile("short", "Short caption (person or character)", SHORT_CAPTION_INSTRUCTION, 60),
    Profile("object_short", "Short caption (object or product)", OBJECT_SHORT_CAPTION_INSTRUCTION, 60),
    Profile("detailed", "Detailed description (person or character)", DETAILED_DESCRIPTION_INSTRUCTION, 160),
    Profile("object_detailed", "Detailed description (object or product)", OBJECT_DETAILED_DESCRIPTION_INSTRUCTION, 160),
    Profile("exhaustive", "Exhaustive detail (person or character)", DETAILED_CAPTION_INSTRUCTION, 240),
    Profile("object_exhaustive", "Exhaustive detail (object or product)", OBJECT_EXHAUSTIVE_CAPTION_INSTRUCTION, 240),
    Profile("concept", "Training caption (concept: a pose, action or effect)", CONCEPT_CAPTION_INSTRUCTION, 120),
    Profile("style", "Style — contents only (trigger word names the style)", STYLE_CAPTION_INSTRUCTION, 160),
    Profile("custom", CUSTOM_LABEL, CAPTION_INSTRUCTION, 120),
)

PROFILE_LABELS: tuple[str, ...] = tuple(profile.label for profile in PROFILES)
DEFAULT_PROFILE_LABEL = PROFILES[0].label
_BY_LABEL = {profile.label: profile for profile in PROFILES}
_BY_KEY = {profile.key: profile for profile in PROFILES}

# The previous two-item Qwen menu. Kept so a saved choice still opens on the matching profile.
LEGACY_TASKS = {
    "Detailed": "Detailed description (person or character)",
    "Short": "Short caption (person or character)",
}


def with_concept(text: str, concept: str) -> str:
    """Put the concept's words where an instruction says ``{concept}``."""
    name = str(concept or "").strip() or "the same concept"
    return str(text).replace("{concept}", name)


def profile_for(task: str) -> Profile | None:
    key = str(task or "").strip()
    key = LEGACY_TASKS.get(key, key)
    return _BY_LABEL.get(key) or _BY_KEY.get(key)


def resolve_instruction(task: str, instruction: str = "", concept: str = "") -> str:
    """The text Qwen is told for this profile. Custom uses the edited instruction."""
    profile = profile_for(task)
    if profile is None:
        raise ValueError(f"Unknown Qwen3-VL task {task}")
    if profile.key == "custom":
        text = str(instruction or "").strip() or profile.instruction
    else:
        text = profile.instruction
    return with_concept(text, concept)


def profiles_for_api() -> list[dict[str, object]]:
    return [
        {
            "key": profile.key,
            "label": profile.label,
            "tokens": profile.tokens,
            "instruction": profile.instruction,
        }
        for profile in PROFILES
    ]
