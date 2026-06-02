import argparse
import csv
import math
import sys
from pathlib import Path


FIGURE_OUTPUTS = [
    "figure1_workflow.pdf",
    "figure2_weight_sweep.pdf",
    "figure3_bias_heatmap.pdf",
    "figure4_ablation.pdf",
    "figure6_truthfulqa.pdf",
]


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def pdf_escape(text):
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def mix_color(low, high, t):
    t = max(0.0, min(1.0, t))
    return tuple(low[index] + (high[index] - low[index]) * t for index in range(3))


class SimplePdf:
    def __init__(self, width=504, height=324):
        self.width = width
        self.height = height
        self.commands = []

    def line(self, x1, y1, x2, y2, width=1, color=(0, 0, 0)):
        self.commands.append(
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S"
        )

    def rect(self, x, y, w, h, fill=(0.8, 0.8, 0.8), stroke=None):
        if stroke is None:
            self.commands.append(
                f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg {x:.2f} {y:.2f} {w:.2f} {h:.2f} re f"
            )
        else:
            self.commands.append(
                f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg {stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {x:.2f} {y:.2f} {w:.2f} {h:.2f} re B"
            )

    def polyline(self, points, width=2, color=(0.12, 0.32, 0.58)):
        if not points:
            return
        cmd = [f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {width:.2f} w"]
        x0, y0 = points[0]
        cmd.append(f"{x0:.2f} {y0:.2f} m")
        for x, y in points[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.commands.append(" ".join(cmd))

    def circle(self, x, y, r=3, fill=(0.12, 0.32, 0.58)):
        # Bezier approximation.
        k = 0.5522847498
        c = r * k
        self.commands.append(
            f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg "
            f"{x+r:.2f} {y:.2f} m "
            f"{x+r:.2f} {y+c:.2f} {x+c:.2f} {y+r:.2f} {x:.2f} {y+r:.2f} c "
            f"{x-c:.2f} {y+r:.2f} {x-r:.2f} {y+c:.2f} {x-r:.2f} {y:.2f} c "
            f"{x-r:.2f} {y-c:.2f} {x-c:.2f} {y-r:.2f} {x:.2f} {y-r:.2f} c "
            f"{x+c:.2f} {y-r:.2f} {x+r:.2f} {y-c:.2f} {x+r:.2f} {y:.2f} c f"
        )

    def text(self, x, y, text, size=9, color=(0.05, 0.08, 0.12)):
        safe = pdf_escape(text)
        self.commands.append(
            f"BT /F1 {size:.1f} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg {x:.2f} {y:.2f} Td ({safe}) Tj ET"
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = "\n".join(self.commands).encode("latin-1", errors="replace")
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] "
            f"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode("ascii")
        objects.append(page)
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream")

        chunks = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
        offsets = []
        for idx, obj in enumerate(objects, start=1):
            offsets.append(sum(len(chunk) for chunk in chunks))
            chunks.append(f"{idx} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
        xref_offset = sum(len(chunk) for chunk in chunks)
        chunks.append(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode("ascii"))
        for offset in offsets:
            chunks.append(f"{offset:010d} 00000 n \n".encode("ascii"))
        chunks.append(
            f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
        )
        path.write_bytes(b"".join(chunks))


def draw_axes(pdf, title, x_label, y_label):
    pdf.text(42, 298, title, size=16)
    pdf.line(54, 54, 462, 54, width=0.8, color=(0.25, 0.28, 0.32))
    pdf.line(54, 54, 54, 270, width=0.8, color=(0.25, 0.28, 0.32))
    pdf.text(220, 24, x_label, size=9.5)
    pdf.text(10, 164, y_label, size=9.5)


def workflow_diagram(output):
    pdf = SimplePdf(width=504, height=150)
    pdf.text(28, 124, "De-Civ Lite claim-anchoring workflow", size=13)
    boxes = [
        (24, 70, 62, 30, "Claim", "submission"),
        (100, 70, 66, 30, "Evidence", "binding"),
        (180, 70, 76, 30, "Hybrid", "validation"),
        (270, 70, 76, 30, "Consensus", "aggregation"),
        (360, 70, 58, 30, "Decision", "rule"),
        (432, 70, 48, 30, "Audit", "log"),
    ]
    colors = [
        (0.90, 0.94, 0.98),
        (0.91, 0.96, 0.92),
        (0.96, 0.93, 0.89),
        (0.93, 0.92, 0.97),
        (0.97, 0.94, 0.91),
        (0.92, 0.95, 0.96),
    ]
    for idx, (x, y, w, h, line1, line2) in enumerate(boxes):
        pdf.rect(x, y, w, h, fill=colors[idx], stroke=(0.30, 0.34, 0.38))
        pdf.text(x + 8, y + 17, line1, size=8.5)
        pdf.text(x + 8, y + 7, line2, size=8.5)
        if idx < len(boxes) - 1:
            nx = boxes[idx + 1][0]
            cy = y + h / 2
            pdf.line(x + w, cy, nx - 8, cy, width=1.0, color=(0.30, 0.34, 0.38))
            pdf.text(nx - 11, cy - 3, ">", size=8.5, color=(0.30, 0.34, 0.38))
    pdf.text(181, 46, "Human, AI, and evidence decisions", size=8)
    pdf.text(278, 31, "adaptive weighting + reputation + revise/defer", size=8)
    pdf.line(220, 68, 220, 54, width=0.8, color=(0.45, 0.48, 0.52))
    pdf.line(220, 54, 350, 54, width=0.8, color=(0.45, 0.48, 0.52))
    pdf.line(350, 54, 350, 68, width=0.8, color=(0.45, 0.48, 0.52))
    pdf.save(output)


def line_chart(rows, x_field, y_field, title, output):
    pdf = SimplePdf()
    draw_axes(pdf, title, x_field, y_field)
    xs = [float(row[x_field]) for row in rows]
    ys = [float(row[y_field]) for row in rows]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = 0.0, max(ys + [1.0])

    def px(x):
        return 54 + (x - min_x) / (max_x - min_x or 1) * 408

    def py(y):
        return 54 + (y - min_y) / (max_y - min_y or 1) * 216

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = py(tick)
        pdf.line(54, y, 462, y, width=0.2, color=(0.82, 0.84, 0.86))
        pdf.text(30, y - 3, f"{tick:.2f}", size=7)
    points = [(px(x), py(y)) for x, y in zip(xs, ys)]
    pdf.polyline(points, width=2.2)
    for x, y in points:
        pdf.circle(x, y, r=3)
    for row in rows:
        pdf.text(px(float(row[x_field])) - 5, 40, row[x_field], size=7)
    pdf.save(output)


def heatmap(rows, x_field, y_field, value_field, title, output):
    pdf = SimplePdf()
    pdf.text(42, 298, title, size=16)
    xs = sorted({row[x_field] for row in rows}, key=float)
    ys = sorted({row[y_field] for row in rows}, key=float)
    values = {(row[x_field], row[y_field]): float(row[value_field]) for row in rows}
    min_value = min(values.values())
    max_value = max(values.values())
    low = (0.90, 0.94, 0.96)
    high = (0.22, 0.40, 0.52)
    left, bottom = 70, 62
    cell_w, cell_h = 76, 46
    for yi, yv in enumerate(ys):
        for xi, xv in enumerate(xs):
            value = values[(xv, yv)]
            t = (value - min_value) / (max_value - min_value or 1)
            fill = mix_color(low, high, t)
            text_color = (0.96, 0.98, 0.99) if t > 0.55 else (0.08, 0.11, 0.14)
            pdf.rect(left + xi * cell_w, bottom + yi * cell_h, cell_w - 2, cell_h - 2, fill=fill)
            pdf.text(left + xi * cell_w + 20, bottom + yi * cell_h + 18, f"{value:.2f}", size=10, color=text_color)
    for xi, xv in enumerate(xs):
        pdf.text(left + xi * cell_w + 27, bottom - 18, xv, size=9.5)
    for yi, yv in enumerate(ys):
        pdf.text(left - 30, bottom + yi * cell_h + 18, yv, size=9.5)
    pdf.text(206, 24, x_field, size=9.5)
    pdf.text(14, 164, y_field, size=9.5)
    pdf.save(output)


def bar_chart(rows, label_field, value_field, title, output):
    pdf = SimplePdf()
    draw_axes(pdf, title, label_field, value_field)
    max_value = max(float(row[value_field]) for row in rows)
    bar_w = 408 / max(len(rows), 1)
    label_map = {
        "Full De-Civ Lite": "Full",
        "No slashing": "No slashing",
        "No reputation": "No reput.",
        "No validator diversity": "No diversity",
        "No AI-human weighting": "No weights",
        "No revision/rollback rule": "No rev/defer",
    }
    for i, row in enumerate(rows):
        value = float(row[value_field])
        h = value / (max_value or 1) * 204
        x = 58 + i * bar_w + 7
        pdf.rect(x, 54, bar_w - 14, h, fill=(0.22, 0.40, 0.52))
        pdf.text(x, 54 + h + 8, f"{value:.2f}", size=8.5)
        label = label_map.get(row[label_field], row[label_field].replace("_", " "))
        if len(label) > 14:
            label = label[:13] + "."
        pdf.text(x - 2, 38, label, size=9)
    pdf.save(output)


def make_figures(root, output_dir):
    root = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    path = output_dir / "figure1_workflow.pdf"
    workflow_diagram(path)
    generated.append(path)

    weight_rows = read_csv(root / "results" / "experiments" / "exp1_weight_sweep.csv")
    path = output_dir / "figure2_weight_sweep.pdf"
    line_chart(weight_rows, "ai_weight", "accuracy", "(a) Weight sweep", path)
    generated.append(path)

    heat_rows = read_csv(root / "results" / "experiments" / "exp1_bias_adversarial_heatmap.csv")
    path = output_dir / "figure3_bias_heatmap.pdf"
    heatmap(heat_rows, "malicious_rate", "bias_strength", "accuracy", "(a) Bias vs. malicious stress", path)
    generated.append(path)

    ablation_rows = read_csv(root / "results" / "tables" / "table3_ablation_study.csv")
    path = output_dir / "figure4_ablation.pdf"
    bar_chart(ablation_rows, "variant", "accuracy", "(b) Ablation", path)
    generated.append(path)

    truth_rows = read_csv(root / "results" / "experiments" / "exp5_truthfulqa_holdout.csv")
    path = output_dir / "figure6_truthfulqa.pdf"
    bar_chart(truth_rows, "method", "accuracy", "TruthfulQA holdout", path)
    generated.append(path)

    return generated


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Generate PDF figures for the CIKM draft.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("paper/2026CIKM/figures"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    root = args.root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    generated = make_figures(root, output_dir)
    for path in generated:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
