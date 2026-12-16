"""Generate a crisp multi-resolution Windows .ico icon for Hospital Service KB (KRR-A02)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

OUT_ICO = Path(__file__).resolve().parent / "hospital_kb.ico"


def generate_icon() -> Path:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark navy medical badge with cyan border
    draw.rounded_rectangle(
        [10, 10, size - 10, size - 10],
        radius=52,
        fill=(11, 31, 61, 255),
        outline=(56, 189, 248, 255),
        width=10,
    )

    # Subtle inner highlight ring
    draw.rounded_rectangle(
        [24, 24, size - 24, size - 24],
        radius=40,
        outline=(30, 64, 115, 220),
        width=3,
    )

    # Knowledge-graph connecting edges behind medical cross
    nodes = [(60, 64), (196, 64), (60, 192), (196, 192)]
    for x, y in nodes:
        draw.line([(128, 128), (x, y)], fill=(56, 189, 248, 165), width=5)

    # Glowing white/cyan medical cross in center
    draw.rounded_rectangle([104, 58, 152, 198], radius=14, fill=(240, 249, 255, 255))
    draw.rounded_rectangle([58, 104, 198, 152], radius=14, fill=(240, 249, 255, 255))

    # Inner accent cross
    draw.rounded_rectangle([114, 72, 142, 184], radius=8, fill=(14, 165, 233, 255))
    draw.rounded_rectangle([72, 114, 184, 142], radius=8, fill=(14, 165, 233, 255))

    # Semantic network corner nodes
    node_colors = [
        (34, 197, 94, 255),   # Green
        (129, 140, 248, 255), # Indigo
        (245, 158, 11, 255),  # Amber
        (56, 189, 248, 255),  # Cyan
    ]
    for (x, y), col in zip(nodes, node_colors):
        r = 16
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255, 255), width=3)

    img.save(
        OUT_ICO,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    print(f"[OK] Generated icon -> {OUT_ICO}")
    return OUT_ICO


if __name__ == "__main__":
    generate_icon()
