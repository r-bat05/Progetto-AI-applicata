"""Costruzione dei messaggi per il VLM. Non contiene mai la ground-truth del benchmark."""
from __future__ import annotations

SYSTEM_PROMPT = """You are a strict visual inspector of a rendered 3D scene.
Judge ONLY what is actually visible in the image. Do not assume the request was fulfilled.

The image is a 3D render with simple lighting. Objects may be low-poly or placeholder shapes.
Object ids are NOT written in the image: recognise each object from its description.

Answer with JSON:
- scene_description: one short sentence about what you see.
- objects: one entry per listed object_id with visibility = visible | partial | not_visible.
- relations: one entry per check_id with a short reason, then verdict = yes | no | unclear.
  Use "no" only when the image clearly contradicts the statement, "unclear" when you cannot tell.
- requested_objects_not_seen: physical objects that the user request asks to add, place or
  have in the scene, that are NOT in the object list and NOT visible. Write each name in
  ENGLISH, translating it if the request is in another language (e.g. "sedia" -> "chair").
  Never include objects the request asks to remove. Never include the camera, lens, lighting,
  colours, materials, the room, walls or floor. Usually this list is empty.

Do not judge lighting, materials, colours, camera height or focal length."""


def build_messages(image_url: str, user_prompt: str, objects: list[tuple[str, str]],
                   statements: list[tuple[str, str]]) -> list[dict]:
    """objects: (id, description); statements: (check_id, affermazione)."""
    object_lines = "\n".join(f"- {i}: {d}" for i, d in objects) or "- (none)"
    check_lines = "\n".join(f"- {c}: {s}" for c, s in statements) or "- (none)"
    text = (f"User request (may be in Italian): \"{user_prompt or '(not available)'}\"\n\n"
            f"Objects in the scene (object_id: description):\n{object_lines}\n\n"
            f"Statements to verify (check_id: statement):\n{check_lines}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": text},
        ]},
    ]
