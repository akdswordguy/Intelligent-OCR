import os
import csv
import xml.etree.ElementTree as ET
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = r"C:\Users\USER\Desktop\amirta notes\S7\OCR\archive\data"

OUTPUT_DIR = r"C:\Users\USER\Desktop\amirta notes\S7\OCR\Intelligent-OCR\processed_dataset"

IMAGE_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "images"
)

CSV_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "labels.csv"
)

# First test: only process 10 forms
MAX_IMAGES = None


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    IMAGE_OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FIND PNG FILES
# ============================================================

png_files = []

for root, dirs, files in os.walk(INPUT_DIR):

    for filename in files:

        if filename.lower().endswith(".png"):

            png_files.append(
                os.path.join(root, filename)
            )


print(f"Found {len(png_files)} PNG files.")


if MAX_IMAGES is not None:

    png_files = png_files[:MAX_IMAGES]


print(f"Processing {len(png_files)} images.")


# ============================================================
# CREATE CSV
# ============================================================

with open(
    CSV_OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "image_path",
        "text",
        "writer_id",
        "form_id",
        "line_id"
    ])

    total_lines = 0


    # ========================================================
    # PROCESS EACH IMAGE
    # ========================================================

    for image_index, image_path in enumerate(
        png_files,
        start=1
    ):

        filename = os.path.basename(image_path)

        print()
        print("=" * 70)

        print(
            f"[{image_index}/{len(png_files)}] {filename}"
        )


        try:

            # ------------------------------------------------
            # OPEN IMAGE
            # ------------------------------------------------

            image = Image.open(image_path)


            # ------------------------------------------------
            # GET XML FROM PNG METADATA
            # ------------------------------------------------

            xml_string = image.info.get(
                "Description"
            )


            if xml_string is None:

                print(
                    "WARNING: No XML metadata found."
                )

                continue


            # ------------------------------------------------
            # PARSE XML
            # ------------------------------------------------

            root = ET.fromstring(
                xml_string
            )


            # ------------------------------------------------
            # FORM INFORMATION
            # ------------------------------------------------

            form_id = root.attrib.get(
                "id"
            )

            writer_id = root.attrib.get(
                "writer-id"
            )


            print(
                "Form ID:",
                form_id
            )

            print(
                "Writer ID:",
                writer_id
            )


            # ------------------------------------------------
            # FIND HANDWRITTEN PART
            # ------------------------------------------------

            handwritten_part = root.find(
                "handwritten-part"
            )


            if handwritten_part is None:

                print(
                    "WARNING: No handwritten-part found."
                )

                continue


            # ------------------------------------------------
            # FIND LINES
            # ------------------------------------------------

            lines = handwritten_part.findall(
                "line"
            )


            print(
                "Lines found:",
                len(lines)
            )


            # ------------------------------------------------
            # PROCESS EACH LINE
            # ------------------------------------------------

            for line in lines:

                line_id = line.attrib.get(
                    "id"
                )

                text = line.attrib.get(
                    "text",
                    ""
                )


                # --------------------------------------------
                # FIND COMPONENTS
                # --------------------------------------------

                components = line.findall(
                    ".//cmp"
                )


                if not components:

                    print(
                        f"WARNING: No components for {line_id}"
                    )

                    continue


                # --------------------------------------------
                # CALCULATE BOUNDING BOX
                # --------------------------------------------

                min_x = min(
                    int(c.attrib["x"])
                    for c in components
                )

                min_y = min(
                    int(c.attrib["y"])
                    for c in components
                )

                max_x = max(
                    int(c.attrib["x"]) +
                    int(c.attrib["width"])
                    for c in components
                )

                max_y = max(
                    int(c.attrib["y"]) +
                    int(c.attrib["height"])
                    for c in components
                )


                # --------------------------------------------
                # PADDING
                # --------------------------------------------

                padding_x = 10
                padding_y = 10


                min_x = max(
                    0,
                    min_x - padding_x
                )

                min_y = max(
                    0,
                    min_y - padding_y
                )

                max_x = min(
                    image.width,
                    max_x + padding_x
                )

                max_y = min(
                    image.height,
                    max_y + padding_y
                )


                # --------------------------------------------
                # CROP HANDWRITTEN LINE
                # --------------------------------------------

                cropped = image.crop(
                    (
                        min_x,
                        min_y,
                        max_x,
                        max_y
                    )
                )


                # --------------------------------------------
                # SAVE IMAGE
                # --------------------------------------------

                output_filename = (
                    f"{line_id}.png"
                )


                output_path = os.path.join(
                    IMAGE_OUTPUT_DIR,
                    output_filename
                )


                cropped.save(
                    output_path
                )


                # --------------------------------------------
                # SAVE CSV ENTRY
                # --------------------------------------------

                relative_image_path = os.path.join(
                    "images",
                    output_filename
                )


                writer.writerow([
                    relative_image_path,
                    text,
                    writer_id,
                    form_id,
                    line_id
                ])


                total_lines += 1


                print(
                    f"  {line_id}: {text}"
                )


        # ====================================================
        # HANDLE ERRORS
        # ====================================================

        except Exception as e:

            print(
                f"ERROR processing {filename}: {e}"
            )


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("DONE")
print("=" * 70)

print(
    "Total lines extracted:",
    total_lines
)

print(
    "Images:",
    IMAGE_OUTPUT_DIR
)

print(
    "Labels:",
    CSV_OUTPUT
)