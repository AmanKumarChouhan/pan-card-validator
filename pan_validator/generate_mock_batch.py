"""Build synthetic fixtures without using real identity images or signatures."""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .media import INDEX, MediaWriter
    from .schema import COLUMNS, DEMO_ID
else:
    from media import INDEX, MediaWriter
    from schema import COLUMNS, DEMO_ID

FONT = ImageFont.load_default()
PEOPLE = [
    ("ROHAN SHARMA", "M"), ("PRIYA NAIR", "F"), ("ARJUN RAO", "M"),
    ("ANANYA SEN", "F"), ("VIKRAM DAS", "M"), ("NEHA JAIN", "F"),
    ("RAHUL VERMA", "M"), ("MEERA PATEL", "F"),
]


def draw_asset(index, photo, defect):
    if photo:
        image = Image.new("RGB", (200, 200), (154, 187, 201))
        pen = ImageDraw.Draw(image)
        pen.ellipse((15, 149, 185, 260), fill=(35, 72, 115))
        pen.ellipse((44, 18, 156, 158), fill=(226, 174, 122), outline="black", width=3)
        pen.chord((44, 15, 156, 99), 180, 360, fill=(44, 37, 36))
        for x in (79, 121):
            pen.ellipse((x-6, 78, x+6, 90), fill="black")
        pen.arc((76, 99, 124, 132), 15, 165, fill="black", width=4)
        pen.text((63, 174), f"TEST {index:05}", fill="white", font=FONT)
        if defect == 13:
            image = image.point(lambda value: int(value * 0.20))
    else:
        image = Image.new("RGB", (200, 70), "white")
        if defect != 14:
            pen = ImageDraw.Draw(image)
            pen.line([(14, 49), (48, 10), (49, 58), (73, 24), (86, 44),
                      (113, 20), (110, 46), (181, 30)], fill="black", width=4)
            pen.text((135, 49), f"T{index:05}", fill="black", font=FONT)
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=95, dpi=(300, 300))
    return encoded.getvalue()


def generate(root: Path, count=15, *, valid_only=False, packed=False):
    if not 1 <= count <= 99999:
        raise ValueError("count must be between 1 and 99999")
    root.mkdir(parents=True, exist_ok=False)
    predictions = {}
    master = root / f"{root.name}_DATA.txt"
    with MediaWriter(root, packed) as assets, \
            master.open("w", encoding="utf-8", newline="") as txt, \
            master.with_suffix(".csv").open("w", encoding="utf-8", newline="") as table:
        writers = (csv.writer(txt, delimiter="|"), csv.writer(table, quoting=csv.QUOTE_ALL))
        for writer in writers:
            writer.writerow(COLUMNS)
        for n in range(1, count + 1):
            defect = 0 if valid_only else n
            name, label = PEOPLE[(n - 1) % len(PEOPLE)]
            if defect == 15:
                name, label = "PRIYA NAIR", "M"
            initial = "Z" if defect == 9 else name.split()[-1][0]
            pan = f"ZZ{chr(65 + n // 10000)}P{initial}{n % 10000:04}X"
            father = "TEST " + name.split()[-1]
            dob = "01/01/2999" if defect == 10 else "14/08/1998"
            photo = f"media/photos/{pan}_P.jpg"
            signature = f"media/signatures/{pan}_S.jpg"
            if defect != 12:
                digest = assets.add(photo, draw_asset(n, True, defect))
                predictions[digest] = {"faces": 1, "gender": label, "conf": 0.95}
            digest = assets.add(signature, draw_asset(n, False, defect))
            predictions[digest] = {"faces": 0}
            qr_pan = "ZZZPT0000X" if defect == 11 else pan
            qr = f"PAN:{qr_pan}|NAME:{name}|FNAME:{father}|DOB:{dob}|SIG:DEMO{n}"
            row = (f"{n:015}", pan, "B20261225_01", name, father, dob, photo,
                   signature, qr, "TEST FLAT 4, BLOCK A", "", "NOIDA",
                   "UTTAR PRADESH", "201301", f"EE{n:09}IN")
            for writer in writers:
                writer.writerow(row)
    manifest = dict(batch_id="B20261225_01", generated_at=datetime.now(timezone.utc).isoformat(),
                    record_count=count, card_stock_type="DEMO_ONLY", synthetic=True,
                    checksum_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),
                    media_sha256=assets.digests)
    if packed:
        manifest[INDEX] = assets.index
    for filename, data in (("manifest.json", manifest), ("demo_predictions.json", predictions)):
        (root / filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(DEMO_ID))
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--valid-only", action="store_true")
    parser.add_argument("--packed", action="store_true", help="Write indexed JPEGs to media.pack")
    args = parser.parse_args()
    try:
        print(generate(args.directory, args.count, valid_only=args.valid_only, packed=args.packed))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
