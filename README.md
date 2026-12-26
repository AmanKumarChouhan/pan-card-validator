# PAN Card Batch Validator

**Check a batch of Indian PAN card applications for data and image problems before a person reviews them for printing.** The program runs locally on a Windows computer. A graphics card is optional.

A PAN is a Permanent Account Number. This tool checks whether the supplied information is complete, consistent and usable under the configured rules. Only the issuing authority can confirm whether a PAN is genuine. The tool has no government connection, makes no identity decision and sends nothing to a printer.

> **Status — working pilot for human review.** The latest CPU test processed 10,000 rows in a median of **7.35 seconds** with the models already loaded. The test used real face photos, fictional application details and generated signatures. Validate the rules on authorized applications before operational use.

[Photo walkthrough](#follow-one-application) · [Change validation rules](#how-to-change-validation-rules) · [Try the demo](#try-the-demo) · [Read the measurements](#what-the-speed-test-measured) · [Install on Windows](#run-on-another-windows-computer) · [Developer guide](DEVELOPMENT.md)

## What problem does this solve?

Imagine receiving 10,000 applications in the morning. A few photos are missing. One applicant's date of birth is in the future. A signature box contains a photograph. In another record, the PAN written in the application differs from the one in the supplied QR information.

Checking one row at a time takes effort and makes errors easy to miss. This program checks the same rules for each row, records the reason for a problem and produces a shorter list for a human reviewer. A batch is simply a group of applications processed together.

## Follow one application

**Try this on the configured laptop.** Double-click **Photo Walkthrough.cmd** in the project folder. It tests the three photos below with the real CPU models and writes three separate pairs of reports. It uses one fictional application and a generated signature. No applicant photos, FairFace images or live records are involved. For a new computer, [install the CPU environment](#run-on-another-windows-computer) first.

![Three versions of one fictional portrait, from left to right evenly lit and sharp, very dark, and out of focus](docs/images/photo-quality.png)

| Left · Clear | Middle · Too dark | Right · Out of focus |
| --- | --- | --- |
| Brightness **136.80** | Brightness **15.36** | Brightness **136.97** |
| Sharpness **733.09** | Sharpness **13.68** | Sharpness **16.16** |
| Passed the checks | Failed light and sharpness checks | Failed sharpness check |

These are measured scores from the [runnable example](pan_validator/walkthrough.py). The portrait was generated for this guide. The program reads the three panels as separate inputs, sizes each to 200 × 200 pixels and encodes it as a JPEG. Scores can vary slightly with software versions. The walkthrough starts with the middle image, tries the right image, then finishes with the left one.

### 1. Receive the application

Imagine a reviewer receives the following fictional record. Each row contains text and references to two images. The generated record uses the same fields as the [15-row demo](#try-the-demo).

| Field | Example | What the program checks |
| --- | --- | --- |
| Acknowledgment | `000000000000001` | Exactly 15 digits and unique within this submission |
| Name and PAN | `ROHAN SHARMA` and `ZZAPS0001X` | The fourth character is P, so the fifth character S must match Sharma |
| Date of birth | `14/08/1998` | A valid date. This example is an adult, so both images are required. |
| Photo and signature | `ZZAPS0001X_P.jpg` and `ZZAPS0001X_S.jpg` | The files belong to the expected row and have the right format and dimensions |
| Postal details | `201301` and `EE000000001IN` | Postal code and tracking number follow the expected patterns |

The supplied QR text for this row is shown below. The validator compares the PAN, name, father's name and date of birth with the row. It also requires a nonempty SIG field. `DEMO1` is a placeholder.

```text
PAN:ZZAPS0001X|NAME:ROHAN SHARMA|FNAME:TEST SHARMA|DOB:14/08/1998|SIG:DEMO1
```

### 2. Check the files and the text

The program checks the batch count and the table's recorded fingerprint. It then validates the row. If the PAN were `ZZAPR0001X` instead, its fifth character R would disagree with Sharma. The row would stop with `ERR_PAN_SURNAME_MISMATCH`. A reviewer would check the source application. The program never invents a replacement PAN.

For the example as supplied, the text passes. The program reads the photo and signature, compares their fingerprints with the batch's list and checks the image dimensions.

### 3. Check the signature and the first photo

| Signature supplied in the walkthrough | Blank example from demo row 14 |
| --- | --- |
| ![Generated black test strokes and a small reference number](docs/images/demo-signature.jpg) | ![An intentionally blank white signature box](docs/images/demo-blank.jpg) |
| **8.83% ink** · passes | **0% ink** · `ERR_BLANK_SIG` |

The program counts dark pixels in the signature box. It accepts between 1% and 45%, inclusive. That checks whether the box contains a plausible amount of writing. It cannot prove who signed.

The **first submission** uses the dark photo. Its brightness is 15.36, below the standard minimum of 55. Its sharpness is also below 80. The reviewer sees this row in `1-dark/quarantine_report.csv`.

```csv
ACK_NO,PAN_NUMBER,ERROR_CODES,SEVERITY,METRICS
000000000000001,ZZAPS0001X,ERR_DARK_PHOTO|ERR_BLURRY_PHOTO,ERROR,"brightness=15.36, blur=13.68, ink=0.08829"
```

The vertical bar separates two findings on the same record. The report calls the sharpness score `blur`. **A higher score means more visible edge detail.** This photo fails before either AI model runs. Ask for a better-lit, in-focus replacement.

### 4. Correct the photo and check again

The **second submission** fixes the lighting. Its sharpness is still only 16.16, so `2-blurry/quarantine_report.csv` contains `ERR_BLURRY_PHOTO`. The applicant needs a focused replacement.

The **third submission** uses the clear photo. Both quality scores pass. YuNet detects one face in the photo and none in the signature. The advisory classifier runs and raises no warning for this example. The same acknowledgment appears in `3-clear/clean_batch.csv`. The report contains only its header. The record is ready for human review.

Each attempt is a separate one-row batch. The program builds fresh checksums for these fictional inputs. In real use, request a corrected batch from the authorized source. Editing the CSV report does not correct the original application.

### 5. Inspect the results yourself

Open **output-walkthrough** in the project folder. Each run creates a new folder with a short random name, so an earlier run stays available for comparison.

```text
output-walkthrough/
  <run folder>/
    1-dark/      clean_batch.csv (0 rows)     quarantine_report.csv (1 error)
    2-blurry/    clean_batch.csv (0 rows)     quarantine_report.csv (1 error)
    3-clear/     clean_batch.csv (1 row)      quarantine_report.csv (0 errors)
```

The counts exclude column headers. The walkthrough uses real ONNX inference on qualifying inputs. The separate **Run Demo.cmd** uses simulated predictions to teach all 15 rule examples. Neither command sends anything to a printer.

### How the complete process fits together

```mermaid
flowchart TD
    A[Receive the table and image files] --> B{Batch intact?}
    B -- No --> C[Stop the whole batch]
    B -- Yes --> D[Check each row and its QR text]
    D -- Error --> E[Record a reason for review]
    D -- Eligible adult --> F[Check photo and signature quality]
    F -- Error --> E
    F -- Pass --> G[Count faces in both images]
    G -- Wrong count --> E
    G -- Pass --> H[Check optional advisory warning]
    D -- Valid minor with no media --> I[Pending review]
    H --> I
    H -- Warning --> E
```

### What gets checked?

| Step | In everyday language | Example of a problem |
| --- | --- | --- |
| 1. Batch integrity | Check the expected row count and whether the supplied table matches its recorded fingerprint. | The file ends after 9,998 of 10,000 rows. |
| 2. Application details | Check the reference number, PAN pattern, surname, names, date of birth, dispatch details and QR text. | A duplicate acknowledgment or a different PAN in the QR text. |
| 3. Photo and signature | Open the JPEGs and check dimensions, darkness, brightness, sharpness and the amount of ink. | A blank signature or a heavily blurred photo. |
| 4. Face checks | Look for exactly one face in an adult photo and none in the signature. | A group photo, or a face in the signature box. |
| 5. Review files | Save the rows that passed hard checks and a report explaining errors and warnings. | A reviewer sees which record needs attention and why. |

The minor rule in this particular specification requires both media paths to be empty for someone under 18. Treat this as a configurable business requirement to confirm with the operator. A row that fails a stage skips later stages. A corrected submission may therefore uncover another problem.

### What the AI does

There are two small computer models. **YuNet** locates faces. It cannot tell who a person is. **Intel retail-0013** predicts one of two appearance labels. If an approved name dictionary is supplied, a high-confidence disagreement can raise a warning. A name or appearance cannot establish a person's gender. This warning never blocks an application. The offline pilot disables the name comparison unless you supply a dictionary.

Checking QR text means comparing fields that another system already extracted. Checking a signature means looking at the image quality and content. Neither step authenticates the document or the signature.

## Try the demo

### On the configured Windows laptop

1. Open the project folder and double-click **Run Demo.cmd**. It uses 15 fictional applications. On a fresh setup, complete the installation below first.
2. Open the **output** folder. Look at **quarantine_report.csv** first. A CSV is a table you can open in a spreadsheet. Import identifier columns as text so leading zeroes stay visible.
3. Compare the report with **clean_batch.csv**. The demo replaces these two files on each run. Reserve this folder for demonstrations.

| Demo rows | What you should see |
| --- | --- |
| 1–8 | Pass the checks |
| 9–11 | Wrong surname initial, future birth date, or inconsistent QR data |
| 12–14 | Missing photograph, dark photograph, or blank signature |
| 15 | A simulated disagreement appears as a warning |

**Why do 15 records produce 9 passing rows and 7 report entries?** Six records have blocking errors. Eight pass without a warning. One passes with a warning and appears in both files. That accounts for all 15. The demo uses predefined answers for the AI step so the example is repeatable.

### How an operator should read the results

| Result | Meaning | Action |
| --- | --- | --- |
| Batch rejected | The input as a whole could not be trusted or processed. | Stop and obtain a corrected batch. |
| Error | A required check failed on this row. | Check the source and request a correction when needed. |
| Warning | The row passed the blocking checks but needs attention. | Review the evidence. Never reject on the appearance label alone. |
| Passed | No blocking rule fired. | Continue the approved human review process. |

The separate CPU pilot names its passing file **pending_review.csv** and writes a **summary.json** with totals in each job folder. No command here grants permission to print.

## How to change validation rules

**First decide which program you are running.** Two sets of limits are already available. Changing a limit affects every record using that set. It does not change previous reports.

| Program | Settings used |
| --- | --- |
| Photo Walkthrough.cmd / Run Demo.cmd / standalone validator | Standard |
| Photo walkthrough with `--pilot` | Pilot for this run |
| Offline CPU review with `python -m pan_validator.pilot` | Standard by default. Add `--calibrated` for pilot limits and classifier calibration. |
| Windows background service, including its FairFace test | Pilot. Restart the service after a saved code change. |

### Compare the two settings without editing code

In VS Code, open **Terminal → New Terminal** in the project folder. Run each command separately.

```powershell
.\.venv\Scripts\python.exe -m pan_validator.walkthrough
.\.venv\Scripts\python.exe -m pan_validator.walkthrough --pilot
```

Both runs should give the same decisions on these three photos. Their scores are far from the boundaries. A photo with brightness **48** and sharpness **90** illustrates the difference. Standard flags it as dark. Pilot lets it continue, provided the remaining checks pass.

| Photo rule | Standard | Pilot | Effect of raising the number |
| --- | ---: | ---: | --- |
| Minimum brightness | 55 | 40 | More dark photos are flagged |
| Maximum brightness | 230 | 215 | Fewer bright photos are flagged |
| Minimum sharpness | 80 | 50 | More soft photos are flagged |

Brightness is the average grayscale value on a scale from 0 (black) to 255 (white). Sharpness is a separate edge-detail score, with no 255 ceiling. Equality passes at each limit. For example, standard brightness 55 passes that check while 54.99 fails.

### Change one rule in VS Code

Suppose you want the **standard** checks to flag more dark photos. There is no settings screen yet. The active values are in [pan_validator/quality.py](pan_validator/quality.py). The JSON reports record previous experiments. Editing them has no effect on validation.

1. Make a separate working copy for practice, or use a new Git branch. Start with a clean copy and keep the original values so you can undo the edit.
2. Open **pan_validator → quality.py**. Press **Ctrl+F**, search for `STANDARD =` and find the following lines.

```python
STANDARD = (55, 230, 80)
PILOT = (40, 215, 50)
```

3. The numbers are **minimum brightness, maximum brightness, minimum sharpness**, in that order. For a small change, replace just the first 55 with 60. Keep the commas and parentheses. Press **Ctrl+S**.

```python
STANDARD = (60, 230, 80)
```

4. A photo scoring 58 would now be flagged as dark. A photo scoring exactly 60 would pass the brightness check. The service still uses `PILOT`, so this edit leaves it unchanged.
5. **See the difference on the included photos.** In your practice copy only, temporarily change 60 to **140** and run **Photo Walkthrough.cmd**. The clear photo scores 136.80. It should now receive `ERR_DARK_PHOTO` and skip AI processing. This intentionally strict value demonstrates the effect of the rule. Restore **55** after the exercise.
6. Run the checks below. For an intentional permanent change, agree on accepted and rejected examples, add boundary tests, then update the matching expected profile in [test_pilot.py](pan_validator/tests/test_pilot.py) and the documentation. That test deliberately catches changes to the agreed defaults. Investigate any other failures before using the new limits.

```powershell
.\.venv\Scripts\python.exe -m pytest -q pan_validator/tests
.\.venv\Scripts\python.exe -m pan_validator.walkthrough
```

If pytest is missing, use the [installation instructions](#run-on-another-windows-computer). The walkthrough starts a new process each time. For a **pilot service change** on the configured laptop, wait until the service is idle. Open **Service Control.cmd**. Choose **7 then 4** for CPU or **6 then 2** for GPU. Choose **1** to check status. Editing GitHub alone does not update an already-running laptop.

### Where to find other rules

| What you want to change | File to open | Search for |
| --- | --- | --- |
| PAN format or surname initial | [rules.py](pan_validator/rules.py) | `valid_pan` or `ERR_PAN_SURNAME_MISMATCH` |
| Age, date of birth or minor handling | [rules.py](pan_validator/rules.py) | `valid_dob`, `minor =` and `ERR_MINOR_MEDIA_PRESENT` |
| QR fields, postal code or dispatch barcode | [rules.py](pan_validator/rules.py) | `qr_valid` or `ERR_INVALID_DISPATCH` |
| Blank signature or excessive ink | [quality.py](pan_validator/quality.py) | `ink < 0.01` or `ink > 0.45`. Fractions 0.01 and 0.45 mean 1% and 45%. |
| Face count or face in a signature | [models/__init__.py](pan_validator/models/__init__.py) | `def assess` |
| Minimum confidence for the advisory warning | [models/__init__.py](pan_validator/models/__init__.py) | `score >= 0.90` and `prediction.conf >= 0.90` |
| Detector sensitivity | [models/open_models.py](pan_validator/models/open_models.py) | `SCORE = 0.85`. Lower scores can increase false detections. |

Image dimensions are also used to allocate memory and prepare model inputs. Changing the width or height requires coordinated changes across the reader, shared buffers, input preparation and tests. Treat that as an engineering change.

For any permanent update, compare both versions on the same approved sample. Count good records incorrectly stopped and faulty records incorrectly passed. More passing records alone do not prove an improvement. Keep the previous version available for rollback.

## What the speed test measured

The target was **under 12 seconds for 10,000 records on CPU**. Each row used a distinct real image file from FairFace's annotated “Indian” category in age bands beginning at 20. This is not evidence of nationality or 10,000 unique people. No real PAN submissions or real applicant signatures were used.

| Workload, 10,000 rows each | CPU median | GPU median |
| --- | ---: | ---: |
| Validator including rule checks, eligible AI calls, report writing and row reconciliation | **7.35 s** | **3.24 s** |
| Both models on all photos, including those that would be screened out | **8.98 s** | **3.69 s** |

A **median** is the middle of three measured times. CPU validation took **7.50, 7.35 and 7.25 seconds**. The second test bypasses quality screening and report writing so that every photo reaches both models. These tests answer different questions. Do not add their times together.

The laptop had an Intel Core i5-13450HX and an NVIDIA RTX 3050 Laptop GPU with 6 GB of graphics memory. The models were already in memory. Timings exclude installation, service startup, preparing the sample and waiting for a job. Earlier runs varied with power, available memory and standby. The numbers describe this test machine.

### Where the 10,000 rows went

| Outcome in the CPU validator | Rows |
| --- | ---: |
| Stopped at brightness or sharpness checks | 1,751 |
| No face after quality screening | 81 |
| More than one face after quality screening | 13 |
| Reached the classifier and passed the blocking checks | 8,155 |
| **Total** | **10,000** |

A flag means the program applied a rule. It does not prove the photograph was unsuitable. For example, a person may consider a flagged photo acceptable for print.

### How reliable were the models?

- **Face detection** found at least one face in 9,884 of the 10,000 supplied face images. This 98.84% detection rate cannot tell us how often a face-free photograph would be mistaken for a face.
- **Appearance classification** agreed with the dataset labels on 8,899 of 10,000 photos on CPU, up from 8,803 before adjustment. That is 96 additional agreements. Agreement improved on images labeled female and fell on images labeled male. The two groups reached 86.73% and 91.00%, respectively.
- **Photo quality** uses adjustable limits. The pilot lets some darker or less sharp images through and flags bright images sooner. The checks were tuned on artificially degraded images. Human print-quality ratings are still needed.

Read the [pilot report](PILOT.md), [CPU measurements](pilot-cpu.json), [GPU measurements](pilot-gpu.json) and [earlier FairFace study](FAIRFACE.md). The test measures agreement with annotations. It gives no overall percentage for whether a PAN application is correct.

## How the project developed

| Change | Why it matters |
| --- | --- |
| Built text checks, image checks and a 15-row demonstration | Operators can see why a record was flagged. |
| Packed many JPEG files into one indexed file | Workers can jump to the correct image without opening thousands of separate files. |
| Allowed multiple workers to prepare images together | The next group can be ready while the computer checks the current group. |
| Replaced research-only weights with bundled YuNet and Intel models | The project includes the model files, source references and license notices. |
| Added a Windows background process | The computer can keep models ready instead of reloading them for every request. |
| Evaluated real photos and adjusted the settings using 203 separate files | The report distinguishes timing, detection coverage, quality flags and classifier agreement. |
| Added an offline CPU pilot and 85 automated checks | A reviewer can test several indexed batches without a graphics card or printer connection. |

## Terms you will see

| Term | Meaning here |
| --- | --- |
| CPU / GPU | The main processor in a computer / a graphics processor that can speed up some calculations. |
| Model / inference | A model is a saved pattern learned from examples. Inference is using it to make a prediction. |
| ONNX / ONNX Runtime | The format of the saved models / the software that runs them. |
| Calibration | Adjusting how scores or limits are interpreted using examples. This did not retrain the models. |
| Service | A program that stays open in the background waiting for work. It uses memory while idle. |
| CSV / JSON | A table of rows and columns / a structured text file used for settings, counts and reports. |
| Manifest / checksum | A contents list for the batch / a fingerprint used to spot a changed file. The fingerprint alone cannot identify who sent it. |
| Repository / clone | The GitHub project with its history / a working copy downloaded to a computer. |

## Run on another Windows computer

The repository includes the code and model files. Python environments, original photos, generated records and private results stay outside GitHub. Installing dependencies may need internet access. Once set up, the validation step runs locally.

1. Install 64-bit Python 3.11 and Git. Sign in with a GitHub account that has access to this repository. Alternatively download the ZIP from GitHub and extract it.
2. Open PowerShell. If you downloaded the ZIP, open PowerShell in the extracted directory and skip the first two commands.
3. Run these commands one line at a time.

```powershell
git clone https://github.com/AmanKumarChouhan/pan-card-validator.git
cd pan-card-validator
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r pan_validator/requirements-cpu.txt
& $py -m pan_validator.pilot --check
& ".\Run Demo.cmd" --no-pause
```

The check should report `ready` and show `CPUExecutionProvider` twice, once per model. The demo should show **9 clean** and **7 reported**. If Python cannot be found, check that Python 3.11 and its Windows launcher are installed. If an import fails, run the install command again using the same `$py`.

### For developers and operators

| Task | Start here |
| --- | --- |
| Understand the files, data layout, thresholds, exit codes and tests | [Developer guide](DEVELOPMENT.md) |
| Run a restricted offline review of approved indexed batches | [CPU pilot](PILOT.md) |
| Start or stop the local Windows worker and change sign-in behavior | [Service guide](SERVICE.md) |
| Understand GPU setup and the older synthetic tests | [GPU notes](GPU-BENCHMARK.md) |
| Review the exact checks and image processing | [Row rules](pan_validator/rules.py) · [Photo checks](pan_validator/quality.py) · [Model code](pan_validator/models/open_models.py) |
| Inspect model origins, changes and distribution conditions | [Model licenses](MODEL-LICENSES.md) |

To run the tests in the CPU environment, use the following commands from the project directory.

```powershell
.\.venv\Scripts\python.exe -m pip install "pytest>=8,<10"
.\.venv\Scripts\python.exe -m pytest -q pan_validator/tests
```

## Privacy and deployment limits

Keep PAN numbers, application forms, signatures, photos, reports, credentials and private sample indexes outside this repository and outside synced folders. The background service accepts synthetic submissions and a fixed local FairFace evaluation. The separate offline CPU pilot is for controlled review of authorized batches. A fresh clone does not automatically start a service.

Before rollout, use representative authorized records, obtain human judgments of image quality, test on the actual target hardware, check data access and retention controls, and review model and dataset terms. The project does not decrypt archives, read a finished card, authenticate QR signatures, verify handwriting or operate a printer.

The evaluation credits Kimmo Karkkainen and Jungseock Joo's [FairFace](https://github.com/joojs/fairface#data), published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local test sampled, resized and re-encoded photos. No FairFace images are distributed in this repository. Third-party model licenses are documented separately. No open-source license has been selected for the original application code.
