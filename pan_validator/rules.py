"""Validate the manifest and evaluate tabular rules before opening any media."""
import csv
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import polars as pl

from .schema import BatchError, COLUMNS


def _read_table(raw):
    # Check widths explicitly. Polars otherwise fills missing trailing fields.
    source = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.reader(source, delimiter="|", strict=True)
    if next(reader, []) != list(COLUMNS):
        raise ValueError("schema")
    normalized = io.StringIO(newline="")
    writer = csv.writer(normalized, delimiter="|")
    writer.writerow(COLUMNS)
    for row in reader:
        if len(row) == 19 and all(
            value.startswith(prefix) for value, prefix in
            zip(row[8:13], ("PAN:", "NAME:", "FNAME:", "DOB:", "SIG:"))
        ):
            # Only the exact unquoted five-part payload shown in the legacy example.
            row[8:13] = ["|".join(row[8:13])]
        if len(row) != len(COLUMNS) or any("\x00" in value for value in row):
            raise ValueError("malformed row")
        writer.writerow(row)
    return pl.read_csv(
        normalized.getvalue().encode(), separator="|", infer_schema=False,
        missing_utf8_is_empty_string=True,
    )


def load_batch(root: Path):
    try:
        control = root / "manifest.json"
        if control.is_symlink():
            raise ValueError("linked manifest")
        manifest = json.loads(control.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest")
        batch_id = manifest["batch_id"]
        count = manifest["record_count"]
        if not isinstance(batch_id, str) or not batch_id.strip() or type(count) is not int or count < 1:
            raise ValueError("metadata")
        master, = root.glob("*_DATA.txt")
        if master.is_symlink() or master.resolve().parent != root.resolve():
            raise ValueError("external master")
        raw = master.read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["checksum_sha256"]:
            raise ValueError("checksum")
        df = _read_table(raw)
        if df.height != count or not isinstance(manifest.get("media_sha256", {}), dict):
            raise ValueError("record count or media index")
        return manifest, df
    except (OSError, KeyError, ValueError, csv.Error, pl.exceptions.PolarsError) as exc:
        raise BatchError("ERR_MANIFEST_MISMATCH") from exc


def check_rows(df, batch_id: str, today: date):
    c = pl.col
    ack, pan, name, dob = (c(key) for key in ("ACK_NO", "PAN_NUMBER", "NAME", "DOB"))
    born = dob.str.to_date("%d/%m/%Y", strict=False)
    birthday_pending = born.dt.strftime("%m%d") > today.strftime("%m%d")
    age = today.year - born.dt.year() - birthday_pending.cast(pl.Int32)
    valid_dob = (dob.str.contains(r"^[0-9]{2}/[0-9]{2}/[0-9]{4}$") &
                 (born <= pl.lit(today)) & age.is_between(0, 110)).fill_null(False)
    minor = valid_dob & (age < 18)
    media_present = (c("PHOTO_PATH") != "") | (c("SIG_PATH") != "")
    valid_pan = pan.str.contains(r"^[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z]$")
    surname = name.str.strip_chars().str.extract(r"(\S+)$", 1).str.slice(0, 1)
    qr = c("QR_PAYLOAD")
    qr_valid = (qr.str.count_matches(r"\|") == 4) & qr.str.contains(r"(?:^|\|)SIG:[^|\r\n]+(?:$|\|)")
    for tag, field in (("PAN", pan), ("NAME", name), ("FNAME", c("FATHER_NAME")), ("DOB", dob)):
        qr_valid &= qr.str.extract(rf"(?:^|\|){tag}:([^|\r\n]+)", 1) == field

    checks = {
        "ERR_INVALID_ACK": ~ack.str.contains(r"^[0-9]{15}$") | ack.is_duplicated(),
        "ERR_INVALID_PAN_FORMAT": ~valid_pan,
        "ERR_PAN_SURNAME_MISMATCH": valid_pan & (pan.str.slice(3, 1) == "P") &
                                    (pan.str.slice(4, 1) != surname).fill_null(True),
        "ERR_BATCH_ID_MISMATCH": c("BATCH_ID") != batch_id,
        "ERR_INVALID_NAME": pl.any_horizontal([
            (c(key).str.strip_chars() == "") | (c(key) != c(key).str.to_uppercase())
            for key in ("NAME", "FATHER_NAME")
        ]),
        "ERR_INVALID_DOB": ~valid_dob,
        "ERR_MINOR_MEDIA_PRESENT": minor & media_present,
        "ERR_QR_MISMATCH": ~qr_valid.fill_null(False),
        "ERR_INVALID_DISPATCH": ~c("PINCODE").str.contains(r"^[1-9][0-9]{5}$") |
                                ~c("SPEEDPOST_BARCODE").str.contains(r"^EE[0-9]{9}IN$") |
                                (c("ADDR_1").str.strip_chars() == ""),
    }
    return df.with_row_index("_id").with_columns(
        minor.alias("_minor"),
        pl.concat_list([pl.when(fail).then(pl.lit(code)) for code, fail in checks.items()])
        .list.drop_nulls().list.join("|").alias("_errors"),
    )
