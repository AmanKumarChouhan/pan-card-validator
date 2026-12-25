"""Fit on the unused tail of the pinned FairFace sample. Write aggregates only."""
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate_fairface import select, decode, COUNT, PROJECT
from .models.open_models import OpenModels
from .models.onnx import _run
from .quality import photo_metrics


def fit(scores, male):
    # Regularized logistic calibration of the unmodified model log odds.
    x = np.column_stack([scores, np.ones(len(scores))])
    prior = np.array([1., 0.])
    params = prior.copy()
    for _ in range(20):
        p = 1 / (1 + np.exp(-(x @ params)))
        gradient = x.T @ (p - male) + 2*(params-prior)
        hessian = (x.T * (p*(1-p))) @ x + 2*np.eye(2)
        delta = np.linalg.solve(hessian, gradient)
        params -= delta
        if np.linalg.norm(delta) < 1e-7:
            break
    if params[0] <= 0:
        raise ValueError("Unexpected probability order")
    return params


def choose_quality(images):
    # Controls approximate severe faults. Originals have no human quality labels.
    original = np.array([photo_metrics(im) for im in images])
    dark = np.array([photo_metrics(cv2.convertScaleAbs(i, alpha=.25))[0] for i in images])
    light = np.array([photo_metrics(cv2.convertScaleAbs(i, alpha=.20, beta=204))[0] for i in images])
    soft = np.array([photo_metrics(cv2.GaussianBlur(i, (0, 0), 2.5))[1] for i in images])
    results = {}
    for name, values, controls, limits, op in (
            ("dark", original[:, 0], dark, [55, 50, 45, 40], np.less),
            ("bright", original[:, 0], light, [230, 225, 220, 215], np.greater),
            ("blur", original[:, 1], soft, [80, 70, 60, 50, 40], np.less)):
        options = []
        for limit in limits:
            hits = int(op(controls, limit).sum())
            flags = int(op(values, limit).sum())
            options.append(dict(limit=limit, original_flags=flags, control_hits=hits))
        valid = [v for v in options if v["control_hits"] >= .95 * options[0]["control_hits"]]
        best = max(valid, key=lambda v: v["control_hits"] - v["original_flags"])
        results[name] = dict(selected=best["limit"], grid=options)
    return results


def main():
    chosen, eligible = select(Path.home() / "AppData/Local/PANValidator/datasets/FairFace-025",
                              calibration=True)
    if len(chosen) != eligible-COUNT or len(chosen) != 203:
        raise ValueError("Calibration partition changed")
    images = []
    for _, _, _, raw in chosen:
        image = cv2.resize(decode(raw), (200, 200), interpolation=cv2.INTER_AREA)
        images.append(decode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))
    male = np.array([item[2] == "M" for item in chosen])
    cv2.setNumThreads(1)
    model = OpenModels()
    boxes = model.detect(images)
    result = dict(photos=len(images), male=int(male.sum()), quality=choose_quality(images))
    settings = {}
    for margin in (None, 0., .1, .2):
        inputs, targets = [], []
        for photo, found, target in zip(images, boxes, male):
            if margin is not None:
                if len(found) != 1:
                    continue
                x1, y1, x2, y2 = found[0]
                dx, dy = round((x2-x1)*margin), round((y2-y1)*margin)
                photo = photo[max(0,y1-dy):y2+dy, max(0,x1-dx):x2+dx]
            inputs.append(photo)
            targets.append(target)
        probabilities = np.concatenate([out[0][:n] for n, _, out in
                                        _run(model.classifier, inputs, model._crop, 64)])
        f, m = np.clip(probabilities.T, 1e-6, 1)
        scores = np.log(m/f)
        scale, bias = fit(scores, np.array(targets))
        adjusted = scores*scale+bias
        settings[str(margin)] = dict(scale=round(float(scale), 6), bias=round(float(bias), 6),
                                     count=len(scores), raw=int(((scores > 0)==targets).sum()),
                                     adjusted=int(((adjusted > 0)==targets).sum()),
                                     loss=float(np.mean(np.logaddexp(0,adjusted)-adjusted*targets)))
    result["classifier"] = settings
    result["margin"] = min(("0.0", "0.1", "0.2"), key=lambda k: settings[k]["loss"])
    text = json.dumps(result, indent=2)
    (PROJECT/"calibration.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
