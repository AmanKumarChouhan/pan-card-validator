# Developer and operator guide

Start with the [project overview](README.md). See the [calibrated results](PILOT.md) for current numbers. The standard validator, offline review tool, background service and synthetic demo have different entry points.

## Choose an entry point

| Goal | Python module | Important behavior |
| --- | --- | --- |
| Learn the rules | `pan_validator.validator --demo` | Needs generated tags. No AI inference. |
| Validate a folder once | `pan_validator.validator` | Standard thresholds. YuNet by default. Provide an approved name dictionary to enable Intel. |
| Review indexed batches offline | `pan_validator.pilot` | CPU, one warm process per invocation, both models, unique review folders. Optional `--calibrated`. |
| Reuse a running worker | `pan_validator.service` | Windows only. Synthetic submissions and one fixed dataset evaluation. |
| Reproduce earlier measurements | `pan_validator.evaluate_fairface` | Original thresholds, optional fixed CUDA shapes and JPEG prefetch. |
| Recompute tuning report | `pan_validator.calibrate` | Uses the other 203 image files. Rewrites calibration.json. Does not change the constants used at runtime. |

## Code map

| File | What to look for |
| --- | --- |
| [validator.py](pan_validator/validator.py) | Input checks, parallel processing and CSV output |
| [rules.py](pan_validator/rules.py) | PAN, dates, QR and dispatch rules |
| [quality.py](pan_validator/quality.py) | JPEG checks and shared input buffers |
| [models/open_models.py](pan_validator/models/open_models.py) | Face decoding, model inputs and classifier probabilities |
| [resident.py](pan_validator/resident.py) | Persistent sessions and job verification |
| [service.py](pan_validator/service.py) | Start, submit, monitor and stop |
| [prepare_open.py](pan_validator/prepare_open.py) | Offline export from checksum-verified sources |
| [media.py](pan_validator/media.py) | Safe relative paths, indexed JPEG reader, sizes and digests |
| [pack.py](pan_validator/pack.py) | Convert a directory to an indexed snapshot |
| [pilot.py](pan_validator/pilot.py) | CPU weight checks, offline review and publication |
| [evaluate_fairface.py](pan_validator/evaluate_fairface.py) | Pinned dataset, repeatable sample, aggregate measurements |
| [calibrate.py](pan_validator/calibrate.py) | Quality controls and fitted adjustments |
| [tests](pan_validator/tests) | Regression cases and temporary synthetic fixtures |

## Installation and offline transfer

Use Python 3.11. The [README](README.md#run-on-another-windows-computer) gives a CPU setup with pinned primary dependencies. For development, `pan_validator/requirements.txt` provides broader version ranges and pytest. Use a separate environment for CUDA. The two ONNX Runtime distributions install the same Python module.

To install without network access, prepare wheels on a connected machine with the same Python version, operating system and architecture. Transfer the reviewed wheel directory to the offline machine.

```powershell
python -m pip download --only-binary=:all: -r pan_validator/requirements.txt -d wheelhouse
python -m pip install --no-index --find-links wheelhouse -r pan_validator/requirements.txt
```

The runtime validation code reads local files. Keep real inputs and review output outside cloud-synced folders. Protect local queues, logs, model files and batch directories. Application data must never be committed.

## Fields in the master table

The 15 columns have a fixed order. Identifiers are strings, including postal codes and acknowledgment numbers.

| Field | Meaning and validation |
| --- | --- |
| `ACK_NO` | Unique 15-digit acknowledgment in this batch |
| `PAN_NUMBER` | Ten-character format, allowed fourth character and surname initial check for individual records |
| `BATCH_ID` | Must match the manifest |
| `NAME`, `FATHER_NAME` | Uppercase, nonempty text |
| `DOB` | Valid DD/MM/YYYY, age 0–110 |
| `PHOTO_PATH`, `SIG_PATH` | Relative media references, both empty for under-18 records under these specific rules |
| `QR_PAYLOAD` | Structured text with PAN, name, parent name, date of birth and a nonempty SIG value |
| `ADDR_1`, `ADDR_2`, `CITY`, `STATE` | Address fields. The first line must be present. There is no address verification service. |
| `PINCODE`, `SPEEDPOST_BARCODE` | Six digits with a nonzero first digit, and EE followed by nine digits and IN |

The reviewed object is an already extracted row plus JPEGs. There is no OCR, QR image decoding, biometric identity comparison, live government lookup or validation of a signed credential.

## Expected results

| Sample rows | Finding | Destination |
| --- | --- | --- |
| 1–8 | All checks pass | Clean |
| 9 | PAN surname initial | Report |
| 10 | Future birth date | Report |
| 11 | Different PAN in QR | Report |
| 12 | Missing photo | Report |
| 13 | Dark photo | Report |
| 14 | Blank signature | Report |
| 15 | Simulated name and photo label disagreement | Both |

The 15 inputs yield **9 clean records and 7 report entries**. The warning is advisory. The clean file includes row 15 because the specification permits all rows without hard errors. The report includes every warning and error in input order. The diagnostic field includes available quality and inference metrics. Import identifiers as text to preserve leading zeros. Treat CSV input as untrusted data when opening it in spreadsheet software.

- `output/clean_batch.csv` retains all 15 input columns. Media paths stay relative to the original input batch.
- `output/quarantine_report.csv` contains `ACK_NO`, `PAN_NUMBER`, `ERROR_CODES`, `SEVERITY`, and `METRICS`.
- Exit code 0 means validation completed. Review the report even when the exit code is 0. Batch rejection returns 2 and normally publishes a header-only clean file plus a batch error. Any nonzero exit forbids release, including filesystem or configuration failures.
- The validator locks its output directory, clears its previous clean file, stages both replacements, then publishes the clean file last. Read after successful process exit. A crash may leave a `.validating` lock. Use a fresh output directory after checking that the prior process stopped.

## Bundled ONNX inference

The standalone validator uses the bundled YuNet detector by default. For authorized non-synthetic input use a separate local output directory.

```powershell
python -m pan_validator.validator D:\offline\BATCH_001 --output D:\offline\results\BATCH_001
```

Add `--cuda` with a compatible GPU runtime to select FP16 CUDA. CPU uses FP32. Missing weights or unavailable requested providers abort validation. Adding `--names PATH` enables the bundled Intel advisory classifier with your own name dictionary. Use this option only for appropriately reviewed testing. The benchmark service enables both models for synthetic fixtures. The `--demo` option continues to use synthetic tags alone. For compatibility, `--detector PATH` opts into the custom SCRFD adapter and `--classifier PATH` pairs a custom classifier with that detector and a dictionary.

The bundled weights have MIT and Apache 2.0 notices. Review [model terms and limitations](MODEL-LICENSES.md) before commercial deployment. The classifier makes an appearance-based prediction. Never use it to establish identity or reject an application. The synthetic name scores are invented fixtures.

## Batch contract

1. Supply `manifest.json` and exactly one UTF-8 `*_DATA.txt`. The manifest requires a nonempty `batch_id`, positive integer `record_count`, and lowercase `checksum_sha256` of the exact TXT bytes. A companion CSV is informational. The [schema](pan_validator/schema.py) defines the ordered header. Enclose QR strings containing pipes in double quotes. The parser accepts the legacy unquoted five-part example when the positions and tags match exactly.
2. The rules check both copies of a duplicate acknowledgment, PAN format and surname initial, uppercase names, batch ID, calendar dates, dispatch fields and QR consistency. The QR requires PAN, NAME, FNAME, DOB and a nonempty SIG. No issuer verification key or signed-message specification was provided. Signature authenticity needs a separate issuer-approved verification step.
3. Age is measured on the machine's local date. Applicants under 18 must have two empty paths and bypass image checks. Adult paths must be simple JPEG filenames under `media/photos/` and `media/signatures/`. PAN-style filenames must match the row and role. Photo dimensions are 200×200 and signatures 200×70, with a 4 MiB cap per file. The demo writes 300 DPI. Thresholds follow the supplied [quality rules](pan_validator/quality.py).
4. An optional `media_sha256` object maps each relative path to its expected SHA-256. If present, missing or mismatched entries reject the row. Generate these digests at the trusted source, authenticate the manifest independently, and keep the input read-only through printing. A checksum alone cannot establish authorship or catch a mix-up that happened before the source generated it.
5. Each stage stops failed rows before the next stage. The final stage expects exactly one face in a photo and none in a signature. Multiple errors within a stage are joined with a pipe.

## Indexed media and shared memory

To prepare an existing batch once, use a new destination directory. This example converts and validates the supplied sample.

```powershell
python -m pan_validator.pack BATCH_20261225_001 BATCH_INDEXED
python -m pan_validator.validator BATCH_INDEXED --demo --output output_indexed
```

The converter copies the control table, leaves the source untouched, verifies existing media digests and writes a standalone snapshot. If an original digest is absent because the batch has no digest map, the converter records the current file's checksum. These locally computed hashes cannot establish source authenticity. Missing images stay missing. Regenerate the snapshot after source changes. Keep it read-only through validation.

For best throughput, have the upstream exporter write the indexed format directly. The generator accepts `--packed` as an example. The binary file `media.pack` concatenates original JPEGs without recompression. The manifest's `media_index_v1` maps each forward-slash path to a byte offset and length. `media_sha256` holds a digest for each entry. The validator checks bounds, rejects overlapping or incomplete layouts and compares digests before image decoding. A missing or damaged pack cannot silently fall back to individual files. The clean CSV still uses the original relative filenames. A printer that only reads individual JPEGs needs the matching original media folder.

Process workers map the pack read-only and write decoded images into exclusive shared slots. Two alternating groups of up to 256 slots use about 79.1 MiB for pixel buffers. Workers fill one group during GPU inference on the other. This avoids serializing about 1.62 GB of pixel arrays per 10,000 all-pass records. The original folder input also benefits from shared memory in process mode.

## Tests and throughput

```powershell
python -m pytest -q pan_validator/tests
python -m pan_validator.benchmark --count 10000 --repeat 3 --workers 6
python -m pan_validator.benchmark --count 1000 --loose --executor both
```

The default benchmark starts a fresh Python validator for every run. Its wall time includes Python startup, opening the batch, all rules, decoding, quality checks, simulated inference, CSV writing and process shutdown. After each timed run, it compares every field in the clean CSV against the source, checks the row count and requires zero flags. Generation, conversion, post-run verification and cleanup are excluded. Use `--existing .bench/BATCH_10000` to reuse the laptop's prepared fixture.

Set `--executor thread` or `--executor process`, `--workers N` and `--batch-size N` (default 32) to tune validation. Auto mode uses threads below 512 rows and processes for larger tables. The default worker limit is six. Total validation time includes coordination and publishing overhead beyond the individual stage measurements.

### Earlier Windows results with simulated predictions

The original validator took 45.43 seconds for 10,000 synthetic rows with 20,000 individual JPEG files and four workers. The indexed version with shared memory took 5.45 seconds with the same worker count. Both measurements exclude interpreter startup.

The six-worker trials used the same prepared batch of 20,000 distinct JPEGs (145,425,490 bytes in the pack). Creating this synthetic input took 18.67 seconds separately. The timings below include two independent invocations of the benchmark, one from the Windows launcher.

| Run | Validation seconds | Seconds including startup and shutdown |
| --- | ---: | ---: |
| Command 1 | 4.69 | 7.36 |
| Command 2 | 4.62 | 7.27 |
| Command 3 | 4.76 | 7.00 |
| Launcher 1 | 4.62 | 7.34 |
| Launcher 2 | 7.11 | 9.79 |
| Launcher 3 | 4.58 | 7.06 |
| **Median** | **4.66** | **7.30** |

All six runs finished below 12 seconds with 10,000 matching output records and zero flags. See [raw timings](benchmark-results.txt). The benchmark uses simulated inference. It does not measure real neural models, GPU performance, cold disk caches or conversion of an existing folder. Test those separately on the intended production host.

## How the two timing tests differ

The service invokes `service_evaluation` with the same model and worker resources used for requests. It prepares a private temporary directory, checks the three source hashes, chooses photos in digest order, and stages a packed batch. The timed validator passes include row validation, media checks, ONNX calls for survivors, CSV writing and verification. The separate all-photo passes decode every JPEG and run both models using aligned crops. They use two decoding threads. Add neither time to the other. A complete evaluation request includes preparation, three timed validations, one uncalibrated comparison, three all-photo runs and cleanup.

The adjusted Intel score uses the model's original female and male probabilities. After clipping each to at least 0.000001, compute the log of male divided by female, apply the fitted scale and offset and convert back with a logistic function. The detector crop and full aligned image use different parameters. Only the pilot profile applies the adjustment. The code requires a confidence of at least 0.90 on both sides of a name disagreement for an advisory warning. No real name matching was evaluated in FairFace.

| Setting | Standard | Pilot |
| --- | ---: | ---: |
| Minimum and maximum mean brightness | 55–230 | 40–215 |
| Minimum variance of the Laplacian | 80 | 50 |
| Signature fraction darker than 200 | 1%–45% | 1%–45% |
| YuNet minimum score | 0.85 | 0.85 |
| Overlap suppression threshold | 0.30 | 0.30 |

A lower sharpness cutoff lets more photos pass. The pilot also tolerates darker photos and flags very bright images sooner. The 203 calibration originals lack human print-quality ratings. See [calibration.json](calibration.json) for the artificial defects and candidate thresholds.

## Reproduce the service evaluation

Use a local Windows folder outside the clone for the [pinned FairFace 0.25 files](FAIRFACE.md). The optional evaluation uses PyArrow 20.0.0. Install it into the same virtual environment **before** starting the service. The following example uses the CPU.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install pyarrow==20.0.0
& $py -m pan_validator.service start --device cpu
& $py -m pan_validator.service status --device cpu
& $py -m pan_validator.service evaluate --device cpu
& $py -m pan_validator.service stop --device cpu
```

Use the filenames and hashes in [evaluate_fairface.py](pan_validator/evaluate_fairface.py). The evaluator expects all three Parquet files directly in `%LOCALAPPDATA%\PANValidator\datasets\FairFace-025`. It will create a local index and attribution file. The command replaces `pilot-cpu.json`. Review the diff before committing new measurements. The GPU configuration and prerequisites are in [GPU-BENCHMARK.md](GPU-BENCHMARK.md). Typical failures include an absent PyArrow package, missing files, digest mismatch, incompatible CUDA runtime, or a service already started from another environment.

## Operational checks

- Run `python -m pan_validator.pilot --check` to verify the two CPU weight hashes and initialize the runtime. The result should show CPUExecutionProvider twice.
- For the offline pilot, keep inputs immutable and use a restricted output path. Review `summary.json` and both CSVs inside the new job directory. Never treat a zero exit code as issuance approval.
- For a repeated benchmark use the same input digest and power mode. Record available memory, software versions, model hashes, first-load time and individual run times. Prevent sleep during measurement.
- If a worker fails, inspect the local job state. Never retry against a directory a downstream process may still consume. Keep the original media paired with its original table.
- Before real deployment validate thresholds against human decisions, include truly face-free images and multiple people, review false alarms by subgroup, and verify the upstream manifest separately.
