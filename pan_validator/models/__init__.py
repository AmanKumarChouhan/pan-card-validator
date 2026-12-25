"""Local inference backends with an explicit, synthetic-only demo mode."""
import json
from dataclasses import dataclass
from pathlib import Path

from ..schema import BatchError


@dataclass(frozen=True)
class Prediction:
    faces: int
    signature_faces: int
    gender: str = ""
    conf: float = 0.0


class Demo:
    def __init__(self, root):
        path = root / "demo_predictions.json"
        if path.is_symlink():
            raise BatchError("ERR_DEMO_FIXTURE")
        self.tags = json.loads(path.read_text(encoding="utf-8"))

    def predict(self, samples):
        results = []
        for sample in samples:
            try:
                photo, signature = (self.tags[key] for key in sample.digests)
                results.append(Prediction(photo["faces"], signature["faces"],
                                          photo.get("gender", ""), photo.get("conf", 0.0)))
            except (KeyError, TypeError) as exc:
                raise BatchError("ERR_DEMO_FIXTURE") from exc
        return results


def assess(prediction, name, dictionary):
    errors = []
    metrics = f"faces={prediction.faces}, signature_faces={prediction.signature_faces}"
    if prediction.faces == 0:
        errors.append("ERR_NO_FACE")
    elif prediction.faces > 1:
        errors.append("ERR_MULTIPLE_FACES")
    if prediction.signature_faces:
        errors.append("ERR_FACE_IN_SIGNATURE")
    if not errors and prediction.gender:
        entry = dictionary.get(name.split()[0])
        if entry:
            label, score = entry["gender"], entry["conf"]
            metrics += (f", name_gender={label}({score:.2f}), "
                        f"photo_gender={prediction.gender}({prediction.conf:.2f})")
            if score >= 0.90 and prediction.conf >= 0.90 and label != prediction.gender:
                errors.append("WARN_GENDER_NAME_MISMATCH")
    return "|".join(errors), metrics


def load_names(path):
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in entries.values():
        if item["gender"] not in ("M", "F") or not 0 <= item["conf"] <= 1:
            raise BatchError("ERR_NAME_DICTIONARY")
    return entries
