# FairFace evaluation on the Windows laptop

These are the earlier measurements before calibration. For current service results see [the pilot report](PILOT.md). The standalone commands here remain available for comparison.

## Results for 10,000 photos

Measurements on the Intel i5-13450HX and NVIDIA RTX 3050 6 GB Laptop GPU with models already loaded. Each time is in seconds for the same 10,000 rows. The two workloads overlap and should not be added together.

| Optimized workload | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| CPU validator | 6.1787 | 6.0796 | 6.1733 | **6.1733** |
| GPU validator | 2.547 | 2.5527 | 2.5225 | **2.547** |
| CPU all images | 7.7264 | 7.7228 | 7.7788 | **7.7264** |
| GPU all images | 3.3036 | 3.214 | 3.2144 | **3.2144** |

The table uses the [repeat CPU test](fairface-cpu-optimized-results.json) and [GPU results from the combined test](fairface-both-optimized-results.json). Both completed every listed run under 12 seconds. Windows recorded Modern Standby during the earlier combined CPU run. The first all-images CPU timing spanned 1,249.511 seconds, followed by 8.7145 and 8.5158 seconds. The original file preserves all three. A fresh CPU run supplied all six CPU measurements above.

### Other runs and conditions

| Run | CPU validator median | GPU validator median | CPU all images, once | GPU all images, once |
| --- | ---: | ---: | ---: | ---: |
| [Initial test, battery observed](fairface-initial-results.json) | 49.2169 | 112.2176 | 28.6739 | 12.2029 |
| [Fixed GPU size trial](fairface-gpu-fixed-results.json) | — | 2.7579 | — | 10.7673 |
| [Original settings on AC](fairface-results.json) | 6.0399 | 47.3051 | 13.5809 | 6.1463 |

Power and available memory varied between runs. Less than 1 GB of RAM was available during parts of the initial test and the original AC test. The fixed GPU trial ended with AC power and around 3 GB available. These are observed laptop timings. They do not establish how much speedup came from any one change. No run measured startup or network time.

### Model results

| Measure | CPU | GPU |
| --- | ---: | ---: |
| YuNet at least one detection | 9,884 / 10,000 | 9,884 / 10,000 |
| YuNet exactly one detection | 9,870 / 10,000 | 9,870 / 10,000 |
| Intel agreement on aligned images | 8,803 / 10,000 (88.03%) | 8,801 / 10,000 (88.01%) |
| Agreement on images labeled male | 5,058 / 5,299 (95.45%) | 5,057 / 5,299 (95.43%) |
| Agreement on images labeled female | 3,745 / 4,701 (79.66%) | 3,744 / 4,701 (79.64%) |
| Intel agreement on validator crops | 5,776 / 6,597 (87.56%) | 5,780 / 6,597 (87.62%) |

YuNet missed 116 images and produced multiple boxes in 14. It found zero faces in 10,000 simulated signatures. Face counts differed for two photos across devices despite identical aggregate counts. Intel's aligned-image output differed for two photos. See the [raw aggregate report](fairface-both-optimized-results.json).

Every validator run accounted for 10,000 rows. Of these, 2,929 were flagged for blur and 1,100 for darkness, with 699 flagged for both. That left 6,670 photos for detection. Another 63 returned no face and 10 returned multiple faces. The classifier ran on 6,597 photos. Of the original sample, 57.76% on CPU and 57.80% on GPU reached classification and matched the reference label. The remaining rows include skipped photos. Quality flags were not checked against human judgments of photo quality.

**Recommendation**  Keep the classifier out of automated approval or rejection. Its agreement gap exceeds 15 percentage points between the two groups. Before setting performance targets for a CPU deployment, repeat the test on the intended hardware with adequate memory, mains power, representative ID-style photos and real negative examples. Validate the blur and brightness thresholds separately.


## What is in each record

A row combines one real FairFace image with a generated signature and placeholder fields. The samples are **not PAN applications**. The test does not verify a PAN, infer nationality, measure identity matching, or validate the name comparison rule. No applicant names or real signatures are used. The 10,000 earlier synthetic rows in `.bench/BATCH_FACE_10000` used variations of one composite face.

The three original [FairFace 0.25 files](https://huggingface.co/datasets/HuggingFaceM4/FairFace) are in `%LOCALAPPDATA%\PANValidator\datasets\FairFace-025`. The local `sample-index.csv` maps each test position to its Parquet file, zero-based row and SHA-256 of the original image bytes. The image bytes are stored in the Parquet image column. Keep the dataset outside shared folders. Each evaluation creates a temporary packed copy, then removes it and the two per-run CSVs. The project retains only the code and aggregate measurements.

### Locate a sampled photo

Open `sample-index.csv` to look up a sample. In VS Code, run the following in the project Python environment to inspect the first image locally. This example reads one row group. The default image viewer may use a local temporary file.

```python
from pathlib import Path
import csv
import hashlib
import io
import os
import pyarrow.parquet as pq
from PIL import Image

folder = Path(os.environ["LOCALAPPDATA"]) / "PANValidator/datasets/FairFace-025"
with (folder / "sample-index.csv").open(newline="") as stream:
    row = next(csv.DictReader(stream))
file = pq.ParquetFile(folder / row["source_file"])
index = int(row["zero_based_row"])
for group in range(file.num_row_groups):
    size = file.metadata.row_group(group).num_rows
    if index < size:
        item = file.read_row_group(group, columns=["image"])["image"][index]
        data = item.as_py()["bytes"]
        assert hashlib.sha256(data).hexdigest() == row["image_sha256"]
        Image.open(io.BytesIO(data)).show()
        break
    index -= size
```

## Selection and timing

* The sample consists of the first 10,000 distinct image digests in sorted order out of 10,203 eligible images. Both splits were pooled. The filters use FairFace's “Indian” category and age bands starting at 20. They exclude the ambiguous 10–19 band. No label or result from either tested model was used for selection. Repeated people may occur. Model training overlap is unknown.
* The runner checks the source hashes, resizes the aligned images to 200 × 200 and encodes JPEGs at quality 95. The YuNet detector uses 128 × 128 inputs, score 0.85 and NMS 0.30. Intel retail-0013 uses 62 × 62 BGR crops. Both run locally with ONNX Runtime, CPU FP32 or CUDA FP16.
* **Validator** times three passes over the same sample for each device. Each includes reading the batch, checking fields and media, quality screening, detection and classification where eligible, writing both CSVs and reconciling IDs. A placeholder name and empty name dictionary prevent spurious name warnings. Times exclude dataset preparation, model load, warmup and service transport. The evaluation reuses the resident worker code in a separate process. The sign-in service remains limited to synthetic jobs.
* **All images** times a separate pass through JPEG decoding, YuNet on all 10,000 photos and 10,000 mock signatures, and Intel on all 10,000 supplied aligned crops. It skips the quality gate, CSV work and detection-conditioned cropping. Its timing is not a full validation time.
* Detection measures the share of supplied face images returning at least one box. The dataset provides aligned crops without reference boxes or a representative set of face-free photos. Precision, localization accuracy, false positives on ordinary photos and mAP cannot be established. Mock signatures are a narrow negative control.
* Intel agreement compares top-1 output to annotators' binary labels. The validator uses the detected face area while the independent test uses the entire aligned crop. The two passes differ in both the images scored and the crop. Neither tests self-identified gender. Keep these outputs out of automated rejection decisions.

## Reproduce locally

From the project folder using Python 3.11 and the configured GPU environment with PyArrow 20.0.0 installed, run

```powershell
.\.venv-gpu\Scripts\python.exe -u -m pan_validator.evaluate_fairface --optimized
```

The optimized test uses two threads to decode upcoming JPEGs in the independent all-images pass. It pads partial GPU batches to 64 with zeros and discards all padding outputs in both passes. Three repetitions verify stable per-image detection counts and classifier outputs in the independent pass. Omit `--optimized` for the original settings. Use `--device gpu --fixed-gpu` for fixed GPU batches with sequential JPEG decoding in the independent pass. These options only affect the evaluation runner. The Windows service configuration is unchanged.

Use `--device cpu` or `--device gpu` to run only that provider. A single-device run writes a separate results file. Use `--dataset` for an alternate local folder containing the three pinned Parquet files. The runner has no download step. See [source filenames and checksums](pan_validator/evaluate_fairface.py).

## Credit and limitations

Kimmo Karkkainen and Jungseock Joo, [FairFace](https://github.com/joojs/fairface#data), 2021. The authors specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which permits commercial use with attribution, license information and notice of changes. The [paper](https://arxiv.org/pdf/1908.04913#page=4) describes human annotations and Flickr source images under Attribution and ShareAlike licenses. Check applicable photo-specific conditions before redistribution. The license does not establish permission from each subject to process their photo in a commercial identity workflow. No dataset images are included in the demo archive.
