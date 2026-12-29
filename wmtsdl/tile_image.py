"""Shared visibility rules for cached tiles, previews and exports."""
from PIL import Image


def has_alpha(image):
    return "A" in image.getbands() or "transparency" in image.info


def on_white(image):
    if not has_alpha(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGB", image.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def is_blank(image):
    rgb = on_white(image) if has_alpha(image) or image.mode != "RGB" else image
    extrema = rgb.getextrema()
    return all(pair == (255,255) for pair in extrema) or all(pair == (0,0) for pair in extrema)
