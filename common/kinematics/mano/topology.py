"""MANO fingertip vertex selection for both backends and ARMANO."""

__all__ = ["resolve_fingertip_vertices"]


def resolve_fingertip_vertices(
    finger_tips_mode: str | tuple[int, int, int, int, int], hand_type: str
) -> list[int] | list[list[int]]:
    """Return vertex indices in thumb, index, middle, ring, pinky order."""
    if isinstance(finger_tips_mode, tuple):
        thumb, index, middle, ring, pinky = finger_tips_mode
        return [thumb, index, middle, ring, pinky]
    if finger_tips_mode == "manopth":
        # https://github.com/hassony2/manopth/blob/master/manopth/manolayer.py
        return [745, 317, 444 if hand_type == "right" else 445, 556, 673]
    if finger_tips_mode == "smplx":
        # https://github.com/vchoutas/smplx/blob/main/smplx/vertex_ids.py
        return [744, 320, 443, 554, 671]
    if finger_tips_mode == "center":
        return [
            [722, 725, 728, 735, 737, 752, 762, 765],
            [307, 312, 318, 324, 329, 339, 349, 352],
            [418, 424, 428, 437, 439, 451, 461, 466],
            [529, 535, 539, 545, 550, 562, 572, 575],
            [646, 652, 656, 662, 667, 679, 689, 692],
        ]
    raise ValueError(f"Invalid finger_tips_mode: {finger_tips_mode}")
