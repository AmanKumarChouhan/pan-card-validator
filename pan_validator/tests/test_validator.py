import csv
import hashlib
import json
from datetime import date

import polars as pl
import pytest
from PIL import Image

from pan_validator import quality
from pan_validator.generate_mock_batch import generate
from pan_validator.models import Prediction, assess
from pan_validator.rules import check_rows, load_batch
from pan_validator.schema import COLUMNS, REPORT
from pan_validator.validator import validate

TODAY = date(2026, 12, 25)


def read(path, sep=","):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def modify_json(path, **changes):
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def batch(tmp_path):
    return generate(tmp_path / "BATCH_TEST")


@pytest.fixture
def out(tmp_path):
    return tmp_path / "output"


def test_full_batch(batch, out, capsys):
    assert validate(batch, out, demo=True, today=TODAY, batch_size=3) == 0
    log = capsys.readouterr().out
    assert all(f"Stage {i}" in log for i in range(4))
    clean = read(out / "clean_batch.csv")
    report = read(out / "quarantine_report.csv")
    original = read(next(batch.glob("*.csv")))
    assert original == read(next(batch.glob("*.txt")), "|")
    assert clean == original[:8] + [original[14]]
    assert list(clean[0]) == list(COLUMNS)
    assert list(report[0]) == list(REPORT)
    assert [r["ERROR_CODES"] for r in report] == [
        "ERR_PAN_SURNAME_MISMATCH", "ERR_INVALID_DOB", "ERR_QR_MISMATCH",
        "ERR_MISSING_MEDIA", "ERR_DARK_PHOTO", "ERR_BLANK_SIG", "WARN_GENDER_NAME_MISMATCH",
    ]
    assert [r["SEVERITY"] for r in report] == ["ERROR"] * 6 + ["WARNING"]
    assert "brightness=" in report[4]["METRICS"]
    assert "photo_gender=M" in report[-1]["METRICS"]
    for key, size in (("PHOTO_PATH", (200, 200)), ("SIG_PATH", (200, 70))):
        with Image.open(batch / clean[0][key]) as im:
            assert im.size == size and im.info["dpi"] == (300, 300)


@pytest.mark.parametrize("fault", ["count", "checksum", "header", "short", "extra", "broken_json"])
def test_failure_replaces_previous_release(batch, out, fault):
    assert validate(batch, out, demo=True) == 0
    manifest = batch / "manifest.json"
    table = next(batch.glob("*.txt"))
    if fault == "count":
        modify_json(manifest, record_count=99)
    elif fault == "checksum":
        table.write_bytes(table.read_bytes() + b"\n")
    elif fault == "broken_json":
        manifest.write_text("{")
    else:
        lines = table.read_bytes().splitlines()
        if fault == "header":
            lines[0] = lines[0].replace(b"ACK_NO", b"ack_no")
        elif fault == "short":
            lines[1] = lines[1].rsplit(b"|", 1)[0]
        else:
            lines[1] += b"|extra"
        table.write_bytes(b"\n".join(lines))
        modify_json(manifest, checksum_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    assert validate(batch, out, demo=True) == 2
    assert not read(out / "clean_batch.csv")
    assert read(out / "quarantine_report.csv")[0]["ERROR_CODES"] == "ERR_MANIFEST_MISMATCH"


def test_legacy_unquoted_qr(batch):
    table = next(batch.glob("*.txt"))
    table.write_bytes(table.read_bytes().replace(b'"', b''))
    modify_json(batch / "manifest.json", checksum_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    _, frame = load_batch(batch)
    assert frame.to_dicts() == read(next(batch.glob("*.csv")))


def test_missing_model_and_demo_guards(batch, out):
    assert validate(batch, out) == 2
    modify_json(batch / "manifest.json", synthetic=False)
    assert validate(batch, out, demo=True) == 2
    assert validate(batch, out, detector=batch / "missing.onnx") == 2
    assert read(out / "quarantine_report.csv")[0]["ERROR_CODES"] == "ERR_MODEL_MISSING"
    assert not read(out / "clean_batch.csv")


@pytest.fixture(scope="module")
def row(tmp_path_factory):
    directory = generate(tmp_path_factory.mktemp("data") / "BATCH", 1)
    return read(next(directory.glob("*.csv")))[0]


def edit(row, **changes):
    updated = dict(row, **changes)
    if "QR_PAYLOAD" not in changes:
        updated["QR_PAYLOAD"] = (
            "PAN:{PAN_NUMBER}|NAME:{NAME}|FNAME:{FATHER_NAME}|DOB:{DOB}|SIG:TEST"
        ).format(**updated)
    return updated


@pytest.mark.parametrize(("changes", "code"), [
    (dict(ACK_NO="1"), "ERR_INVALID_ACK"),
    (dict(ACK_NO="０"*15), "ERR_INVALID_ACK"),
    (dict(PAN_NUMBER="ABCDS1234F"), "ERR_INVALID_PAN_FORMAT"),
    (dict(PAN_NUMBER="ABCPZ1234F"), "ERR_PAN_SURNAME_MISMATCH"),
    (dict(PAN_NUMBER="ABCCZ1234F"), ""),
    (dict(NAME="Rohan Sharma"), "ERR_INVALID_NAME"),
    (dict(BATCH_ID="wrong"), "ERR_BATCH_ID_MISMATCH"),
    (dict(DOB="29/02/2023"), "ERR_INVALID_DOB"),
    (dict(DOB="1/2/2002"), "ERR_INVALID_DOB"),
    (dict(DOB="26/12/2026"), "ERR_INVALID_DOB"),
    (dict(DOB="25/12/1915"), "ERR_INVALID_DOB"),
    (dict(DOB="26/12/1915"), ""),
    (dict(DOB="26/12/2008"), "ERR_MINOR_MEDIA_PRESENT"),
    (dict(DOB="25/12/2008"), ""),
    (dict(DOB="25/12/2026", PHOTO_PATH="", SIG_PATH=""), ""),
    (dict(QR_PAYLOAD=""), "ERR_QR_MISMATCH"),
    (dict(ADDR_1="  "), "ERR_INVALID_DISPATCH"),
    (dict(PINCODE="012345"), "ERR_INVALID_DISPATCH"),
    (dict(SPEEDPOST_BARCODE="EE123IN"), "ERR_INVALID_DISPATCH"),
])
def test_text_rules(row, changes, code):
    result = check_rows(pl.DataFrame([edit(row, **changes)]), row["BATCH_ID"], TODAY)
    assert result[0, "_errors"] == code


@pytest.mark.parametrize("tag", ["PAN:", "NAME:", "FNAME:", "DOB:", "SIG:"])
def test_qr_fields(row, tag):
    changed = row["QR_PAYLOAD"].replace(tag, tag+"X" if tag != "SIG:" else "PAN:")
    result = check_rows(pl.DataFrame([dict(row, QR_PAYLOAD=changed)]), row["BATCH_ID"], TODAY)
    assert result[0, "_errors"] == "ERR_QR_MISMATCH"


def test_all_duplicates_rejected(row):
    assert check_rows(pl.DataFrame([row, row]), row["BATCH_ID"], TODAY)["_errors"].to_list() == [
        "ERR_INVALID_ACK", "ERR_INVALID_ACK"
    ]


def test_minor_and_rejected_rows_bypass_media(batch, out, monkeypatch):
    table = next(batch.glob("*.txt"))
    rows = read(table, "|")
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, delimiter="|")
        writer.writeheader()
        writer.writerow(edit(rows[0], DOB="01/01/2020", PHOTO_PATH="", SIG_PATH=""))
        writer.writerow(edit(rows[1], PINCODE="", ACK_NO="invalid"))
    modify_json(batch / "manifest.json", record_count=2,
                checksum_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
    monkeypatch.setattr(quality, "inspect", lambda _: pytest.fail("unexpected media access"))
    assert validate(batch, out, demo=True, today=TODAY, workers=1) == 0
    assert len(read(out / "clean_batch.csv")) == 1
    assert read(out / "quarantine_report.csv")[0]["ERROR_CODES"] == "ERR_INVALID_ACK|ERR_INVALID_DISPATCH"


@pytest.mark.parametrize(("key", "value", "code"), [
    ("PHOTO_PATH", 255, "ERR_OVEREXPOSED_PHOTO"),
    ("PHOTO_PATH", 122, "ERR_BLURRY_PHOTO"),
    ("SIG_PATH", 0, "ERR_INVALID_SIG_BOX"),
    ("SIG_PATH", 255, "ERR_BLANK_SIG"),
    ("PHOTO_PATH", b"", "ERR_MISSING_MEDIA"),
    ("SIG_PATH", b"bad", "ERR_INVALID_MEDIA"),
])
def test_bad_images(batch, row, key, value, code):
    path = batch / row[key]
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        Image.new("L", (200, 200 if key == "PHOTO_PATH" else 70), value).save(path)
    sample = quality.inspect((0, batch, row["PAN_NUMBER"], row["PHOTO_PATH"], row["SIG_PATH"], None))
    assert code in sample.errors and not sample.images


def test_paths_and_hashes(batch, out, row):
    task = (0, batch, row["PAN_NUMBER"], "media/photos/../x.jpg", row["SIG_PATH"], None)
    assert quality.inspect(task).errors == "ERR_INVALID_MEDIA_PATH"
    originals = read(next(batch.glob("*.csv")))
    (batch / row["PHOTO_PATH"]).write_bytes((batch / originals[1]["PHOTO_PATH"]).read_bytes())
    assert validate(batch, out, demo=True) == 0
    assert read(out / "quarantine_report.csv")[0]["ERROR_CODES"] == "ERR_MEDIA_MISMATCH"


def test_stage_three_rejections_and_prior_failures(batch, out):
    rows = read(next(batch.glob("*.csv")))
    digests = json.loads((batch / "manifest.json").read_text())["media_sha256"]
    tags = batch / "demo_predictions.json"
    predictions = json.loads(tags.read_text())
    predictions[digests[rows[0]["PHOTO_PATH"]]]["faces"] = 0
    predictions[digests[rows[1]["PHOTO_PATH"]]]["faces"] = 2
    predictions[digests[rows[2]["SIG_PATH"]]]["faces"] = 1
    # No inference data is needed for a bad PAN or a dark image.
    for i in (8, 12):
        del predictions[digests[rows[i]["PHOTO_PATH"]]]
    tags.write_text(json.dumps(predictions))
    assert validate(batch, out, demo=True) == 0
    assert [entry["ERROR_CODES"] for entry in read(out / "quarantine_report.csv")[:3]] == [
        "ERR_NO_FACE", "ERR_MULTIPLE_FACES", "ERR_FACE_IN_SIGNATURE"
    ]
    assert len(read(out / "clean_batch.csv")) == 6


def test_partial_inference_failure_never_publishes_rows(batch, out):
    tags = batch / "demo_predictions.json"
    predictions = json.loads(tags.read_text())
    predictions.popitem()
    tags.write_text(json.dumps(predictions))
    assert validate(batch, out, demo=True, batch_size=2) == 2
    assert not read(out / "clean_batch.csv")
    assert read(out / "quarantine_report.csv")[0]["ERROR_CODES"] == "ERR_DEMO_FIXTURE"


@pytest.mark.parametrize(("prediction", "score", "error"), [
    (Prediction(0, 0), .95, "ERR_NO_FACE"),
    (Prediction(2, 0), .95, "ERR_MULTIPLE_FACES"),
    (Prediction(1, 1), .95, "ERR_FACE_IN_SIGNATURE"),
    (Prediction(1, 0, "M", .90), .90, "WARN_GENDER_NAME_MISMATCH"),
    (Prediction(1, 0, "M", .89), .90, ""),
    (Prediction(1, 0, "M", .90), .89, ""),
    (Prediction(1, 0, "F", .95), .99, ""),
])
def test_model_rules(prediction, score, error):
    entries = {"PRIYA": {"gender": "F", "conf": score}}
    assert assess(prediction, "PRIYA NAIR", entries)[0] == error
    if prediction.faces == 1 and not prediction.signature_faces:
        assert assess(prediction, "UNKNOWN", entries)[0] == ""
