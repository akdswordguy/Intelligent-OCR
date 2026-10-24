"""Build human-reviewable modality-label candidates from the 10-page audit."""

from __future__ import annotations

import ast
import csv
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAYOUT_ENV = PROJECT_ROOT / ".layout-venv"
LAYOUT_PYTHON = LAYOUT_ENV / "Scripts" / "python.exe"
if not LAYOUT_PYTHON.is_file():
    raise SystemExit(f"Missing isolated Heron environment: {LAYOUT_PYTHON}")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.modality_heron.audit_modality_features_multipage import (  # noqa: E402
    FEATURE_NAMES,
    PAGE_PATHS,
    _features,
    _line_regions,
    _load_page_and_xml,
)


AUDIT_CSV_PATH = PROJECT_ROOT / "outputs" / "debug" / "multipage_modality_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "debug" / "modality_candidates"
CSV_PATH = PROJECT_ROOT / "outputs" / "debug" / "modality_candidates.csv"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "debug" / "modality_candidate_summary.csv"
CONTACT_SHEET_PATH = PROJECT_ROOT / "outputs" / "debug" / "modality_candidate_contact_sheet.png"

PREVIEW_SIZE = (256, 96)
TEXT_LIKE_CATEGORIES = {
    "caption",
    "code",
    "document_index",
    "footnote",
    "form",
    "key_value_region",
    "list_item",
    "page_footer",
    "page_header",
    "section_header",
    "text",
    "title",
}


def _page_map() -> dict[str, Path]:
    pages = {path.stem: path for path in PAGE_PATHS}
    if len(pages) != 10:
        raise RuntimeError(f"Expected 10 unique selected pages, found {len(pages)}")
    missing = [str(path) for path in PAGE_PATHS if not path.is_file()]
    if missing:
        raise FileNotFoundError("Selected IAM page(s) are missing:\n- " + "\n- ".join(missing))
    return pages


def _load_audit_rows() -> list[dict[str, str]]:
    if not AUDIT_CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Existing Heron audit CSV was not found: {AUDIT_CSV_PATH}\n"
            "Run the 10-page audit first with .layout-venv, then rerun this script."
        )
    with AUDIT_CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected_page_ids = set(_page_map())
    heron_rows = [row for row in rows if row["source_type"].startswith("heron_") and row["page_id"] in selected_page_ids]
    if not heron_rows:
        raise ValueError("The existing audit CSV contains no reusable Heron-derived rows for the selected pages")
    return heron_rows


def _parse_bbox(value: str) -> tuple[int, int, int, int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, tuple) or len(parsed) != 4:
        raise ValueError(f"Invalid bbox in audit CSV: {value}")
    return tuple(int(round(float(coordinate))) for coordinate in parsed)


def _clamp_bbox(bbox: tuple[int, int, int, int], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    x0, y0, x1, y1 = bbox
    clamped = (max(0, min(width, x0)), max(0, min(height, y0)), max(0, min(width, x1)), max(0, min(height, y1)))
    if clamped[2] <= clamped[0] or clamped[3] <= clamped[1]:
        raise ValueError(f"Invalid crop after clamping: {bbox} for image size {image_size}")
    return clamped


def _normalized_preview(image: Image.Image) -> Image.Image:
    target_width, target_height = PREVIEW_SIZE
    scale = min(target_width / image.width, target_height / image.height)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    preview = Image.new("RGB", PREVIEW_SIZE, "white")
    offset = ((target_width - resized.width) // 2, (target_height - resized.height) // 2)
    preview.paste(resized, offset)
    return preview


def _write_candidate_crop(candidate_id: str, image: Image.Image) -> tuple[str, int, int]:
    original_path = OUTPUT_DIR / "original" / f"{candidate_id}.png"
    preview_path = OUTPUT_DIR / "normalized" / f"{candidate_id}.png"
    original_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(original_path)
    preview = _normalized_preview(image)
    preview.save(preview_path)
    return str(original_path.relative_to(PROJECT_ROOT)), preview.width, preview.height


def _base_row(
    candidate_id: str,
    page_id: str,
    writer_id: str,
    source: str,
    candidate_label: str,
    label_confidence: str,
    heron_category: str,
    heron_confidence: str | float,
    bbox: tuple[int, int, int, int],
    image: Image.Image,
    handwritten_overlap: str | float,
    overlap_classification: str,
) -> dict[str, object]:
    x0, y0, x1, y1 = bbox
    row: dict[str, object] = {
        "candidate_id": candidate_id,
        "page_id": page_id,
        "form_id": page_id,
        "writer_id": writer_id,
        "source": source,
        "candidate_label": candidate_label,
        "label_confidence": label_confidence,
        "heron_category": heron_category,
        "heron_confidence": heron_confidence,
        "bbox_x1": x0,
        "bbox_y1": y0,
        "bbox_x2": x1,
        "bbox_y2": y1,
        "width": x1 - x0,
        "height": y1 - y0,
        "normalized_width": PREVIEW_SIZE[0],
        "normalized_height": PREVIEW_SIZE[1],
        "handwritten_overlap": handwritten_overlap,
        "overlap_classification": overlap_classification,
    }
    row.update(_features(image))
    return row


def _label_for_heron_row(row: dict[str, str]) -> tuple[str, str, str]:
    category = row["heron_category"]
    overlap_classification = row["overlap_classification"]
    if overlap_classification == "handwritten-overlap":
        return "mixed_candidate", "low", "heron_handwritten_overlap"
    if overlap_classification == "ambiguous":
        return "ambiguous_candidate", "low", "heron_ambiguous"
    if overlap_classification == "non-handwritten" and category in TEXT_LIKE_CATEGORIES:
        return "printed_candidate", "medium", "heron_non_handwritten_text_like"
    return "other_candidate", "high", "heron_other"


def _build_rows(page_map: dict[str, Path], heron_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    pages: dict[str, tuple[Image.Image, str, dict[str, tuple[int, int, int, int]]]] = {}
    for page_id, page_path in page_map.items():
        page, root = _load_page_and_xml(page_path)
        line_regions = {line_id: bbox for line_id, bbox in _line_regions(root, page.size)}
        writer_id = root.attrib.get("writer-id", "")
        pages[page_id] = (page, writer_id, line_regions)

    rows: list[dict[str, object]] = []
    candidate_index = 1
    seen_heron_samples: set[tuple[str, str, str]] = set()

    for page_id in sorted(pages):
        page, writer_id, line_regions = pages[page_id]
        for line_id, bbox in line_regions.items():
            candidate_id = f"candidate-{candidate_index:04d}"
            candidate_index += 1
            image = page.crop(bbox)
            crop_path, _, _ = _write_candidate_crop(candidate_id, image)
            row = _base_row(candidate_id, page_id, writer_id, "iam_handwritten", "handwritten", "high", "", "", bbox, image, 1.0, "handwritten-ground-truth")
            row["line_id"] = line_id
            row["crop_path"] = crop_path
            row["normalized_crop_path"] = str((OUTPUT_DIR / "normalized" / f"{candidate_id}.png").relative_to(PROJECT_ROOT))
            rows.append(row)

        page_heron_rows = [row for row in heron_rows if row["page_id"] == page_id]
        for audit_row in page_heron_rows:
            dedupe_key = (audit_row["page_id"], audit_row["sample_id"], audit_row["bbox"])
            if dedupe_key in seen_heron_samples:
                continue
            seen_heron_samples.add(dedupe_key)
            bbox = _clamp_bbox(_parse_bbox(audit_row["bbox"]), page.size)
            candidate_label, label_confidence, source = _label_for_heron_row(audit_row)
            candidate_id = f"candidate-{candidate_index:04d}"
            candidate_index += 1
            image = page.crop(bbox)
            crop_path, _, _ = _write_candidate_crop(candidate_id, image)
            row = _base_row(
                candidate_id,
                page_id,
                writer_id,
                source,
                candidate_label,
                label_confidence,
                audit_row["heron_category"],
                audit_row["heron_confidence"],
                bbox,
                image,
                audit_row["handwriting_overlap"],
                audit_row["overlap_classification"],
            )
            row["line_id"] = ""
            row["crop_path"] = crop_path
            row["normalized_crop_path"] = str((OUTPUT_DIR / "normalized" / f"{candidate_id}.png").relative_to(PROJECT_ROOT))
            rows.append(row)
    return rows


def _write_csv(rows: list[dict[str, object]]) -> None:
    fields = [
        "candidate_id", "page_id", "form_id", "writer_id", "line_id", "source", "candidate_label", "label_confidence",
        "heron_category", "heron_confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "width", "height",
        "normalized_width", "normalized_height", "handwritten_overlap", "overlap_classification", "crop_path", "normalized_crop_path",
        *FEATURE_NAMES,
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(rows: list[dict[str, object]]) -> None:
    fields = ["candidate_label", "heron_category", "page_id", "form_id", "writer_id", "candidate_count"]
    grouped: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for row in rows:
        key = (str(row["candidate_label"]), str(row["heron_category"]), str(row["page_id"]), str(row["form_id"]), str(row["writer_id"]))
        grouped[key] += 1
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, count in sorted(grouped.items()):
            writer.writerow(dict(zip(fields[:-1], key), candidate_count=count))


def _contact_sheet(rows: list[dict[str, object]]) -> None:
    groups = ["handwritten", "printed_candidate", "mixed_candidate", "ambiguous_candidate", "other_candidate"]
    colors = {
        "handwritten": (42, 157, 143),
        "printed_candidate": (231, 111, 81),
        "mixed_candidate": (244, 162, 97),
        "ambiguous_candidate": (128, 96, 160),
        "other_candidate": (100, 100, 100),
    }
    columns = 5
    cell_width, cell_height, section_height = 260, 145, 42
    grouped = {group: [row for row in rows if row["candidate_label"] == group] for group in groups}
    total_height = sum(section_height + max(1, (len(grouped[group]) + columns - 1) // columns) * cell_height for group in groups)
    sheet = Image.new("RGB", (columns * cell_width, max(1, total_height)), "white")
    draw = ImageDraw.Draw(sheet)
    y_offset = 0
    for group in groups:
        group_rows = grouped[group]
        draw.rectangle((0, y_offset, sheet.width, y_offset + section_height), fill=colors[group])
        draw.text((12, y_offset + 12), f"{group} ({len(group_rows)})", fill="white")
        y_offset += section_height
        for index, row in enumerate(group_rows):
            x_offset = (index % columns) * cell_width
            cell_y = y_offset + (index // columns) * cell_height
            image_path = PROJECT_ROOT / str(row["normalized_crop_path"])
            with Image.open(image_path) as source:
                preview = source.convert("RGB")
            sheet.paste(preview, (x_offset + 2, cell_y + 2))
            label = f"{row['candidate_id']}\n{row['candidate_label']}"
            draw.multiline_text((x_offset + 5, cell_y + 103), label, fill=(20, 20, 20))
        y_offset += max(1, (len(group_rows) + columns - 1) // columns) * cell_height
    sheet.save(CONTACT_SHEET_PATH)


def main() -> None:
    page_map = _page_map()
    heron_rows = _load_audit_rows()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = _build_rows(page_map, heron_rows)
    _write_csv(rows)
    _write_summary(rows)
    _contact_sheet(rows)
    print("Modality candidate dataset created")
    print(f"Pages: {len(page_map)}")
    print(f"Candidates: {len(rows)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Contact sheet: {CONTACT_SHEET_PATH}")


if __name__ == "__main__":
    main()