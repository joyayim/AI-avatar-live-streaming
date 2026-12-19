"""Playback rules for recorded/generated motion, independent of the renderer."""


def frame_index(size, index, playback="mirror"):
    if size < 1:
        raise ValueError("A motion bank must contain frames")
    if playback == "forward":
        return index % size
    if playback == "once":
        return min(index, size - 1)
    turn, offset = divmod(index, size)
    return offset if turn % 2 == 0 else size - offset - 1


def can_switch_motion(size, index, batch_size, settings):
    """Finish an anchored gesture before changing banks, including partial batches.

    A forward loop may have wrapped by up to one batch when checked. Both ends
    of an anchored clip show the same resting pose, so switching there is safe.
    """
    if not settings.get("complete_before_switch") or index == 0:
        return True
    if settings.get("playback") == "once":
        return index >= size
    return index >= size and index % size < batch_size
