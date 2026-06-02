"""Build a contact sheet from rendered PDF page PNG files."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def page_number(path: Path) -> int:
    return int(path.stem.rsplit("-", 1)[-1])


def render_contact_sheet(input_dir: Path, output_path: Path) -> None:
    paths = sorted(input_dir.glob("deciv_page-*.png"), key=page_number)
    if not paths:
        raise SystemExit(f"No rendered page PNGs found in {input_dir}")

    thumb_w, thumb_h = 420, 560
    margin = 24
    label_h = 32
    cols = 2
    rows = (len(paths) + cols - 1) // cols
    sheet_w = cols * thumb_w + (cols + 1) * margin
    sheet_h = rows * (thumb_h + label_h) + (rows + 1) * margin

    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)

    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_w, thumb_h))
        x = margin + (index % cols) * (thumb_w + margin)
        y = margin + (index // cols) * (thumb_h + label_h + margin)
        draw.text((x, y), path.name, fill=(0, 0, 0))
        sheet.paste(image, (x, y + label_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("tmp/pdfs"))
    parser.add_argument("--output", type=Path, default=Path("tmp/pdfs/deciv_contact_sheet.png"))
    args = parser.parse_args()
    render_contact_sheet(args.input_dir, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
