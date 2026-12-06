"""Draw original, deterministic test photos for the mock UI."""

from pathlib import Path

from PIL import Image, ImageDraw


def landscape(path: Path) -> None:
    photo = Image.new("RGB", (2400, 1350), "#adc3cc")
    draw = ImageDraw.Draw(photo)
    draw.polygon([(0, 600), (700, 530), (1400, 580), (2400, 450), (2400, 1350), (0, 1350)], fill="#6d8258")
    draw.polygon([(980, 550), (1100, 550), (1610, 1350), (490, 1350)], fill="#ada085")
    draw.rectangle((500, 430, 520, 900), fill="#303e39")
    draw.rounded_rectangle((398, 413, 620, 526), radius=14, fill="#b65c33", outline="#f4e5c1", width=9)
    draw.rectangle((1720, 580, 2010, 845), fill="#947b64", outline="#373328", width=8)
    draw.polygon([(1685, 580), (1860, 450), (2050, 580)], fill="#503a31")
    draw.rectangle((1820, 700, 1890, 845), fill="#46392f")
    photo.save(path, optimize=True)


def portrait(path: Path) -> None:
    photo = Image.new("RGB", (720, 1000), "#e4d6c8")
    draw = ImageDraw.Draw(photo)
    draw.polygon([(0, 590), (720, 590), (720, 1000), (0, 1000)], fill="#8b9897")
    draw.rectangle((195, 192, 373, 770), fill="#4c565b", outline="#3b4145", width=5)
    draw.rectangle((216, 234, 350, 486), fill="#87a89c")
    draw.ellipse((530, 568, 638, 665), fill="#427c54")
    draw.polygon([(537, 617), (634, 617), (614, 741), (555, 741)], fill="#af7153")
    draw.rounded_rectangle((34, 740, 160, 845), radius=12, fill="#c2965d")
    photo.save(path, optimize=True)


if __name__ == "__main__":
    examples = Path(__file__).resolve().parents[1] / "examples"
    landscape(examples / "synthetic-landscape.png")
    portrait(examples / "synthetic-portrait.png")
