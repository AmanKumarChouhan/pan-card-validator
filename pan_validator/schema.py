"""Shared interchange format. Identifiers always remain strings."""

COLUMNS = (
    "ACK_NO", "PAN_NUMBER", "BATCH_ID", "NAME", "FATHER_NAME", "DOB",
    "PHOTO_PATH", "SIG_PATH", "QR_PAYLOAD", "ADDR_1", "ADDR_2", "CITY",
    "STATE", "PINCODE", "SPEEDPOST_BARCODE",
)
REPORT = ("ACK_NO", "PAN_NUMBER", "ERROR_CODES", "SEVERITY", "METRICS")
DEMO_ID = "BATCH_20261225_001"


class BatchError(Exception):
    """Reject the whole batch without releasing any rows."""
