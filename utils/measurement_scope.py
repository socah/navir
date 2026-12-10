"""Modality scope for physical/timing measurements, not accuracy or training."""


def is_visual_measurement(config, name=""):
    """Accept video-only and audio+video; reject audio-only controls.

    Older measurement reports may lack the recipe, so use their model name as
    a fallback. Explicit modality flags always take precedence over naming.
    """
    data = config.get("data_params") or {}
    model = config.get("model") or {}
    use_video = data.get("use_video", model.get("use_video"))
    if use_video is not None:
        return bool(use_video)
    return not ("audio" in name.lower() and "video" not in name.lower())
