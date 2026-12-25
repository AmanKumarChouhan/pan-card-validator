# PAN Card Batch Validator

**Check a batch of Indian PAN card applications for data and image problems before a person reviews them for printing.** The program runs locally on a Windows computer. A graphics card is optional.

A PAN is a Permanent Account Number. This tool checks whether the supplied information is complete, consistent and usable under the configured rules. Only the issuing authority can confirm whether a PAN is genuine. The tool has no government connection, makes no identity decision and sends nothing to a printer.

> **Status — working pilot for human review.** The latest CPU test processed 10,000 rows in a median of **7.35 seconds** with the models already loaded. The test used real face photos, fictional application details and generated signatures. Validate the rules on authorized applications before operational use.

[See a worked example](#follow-one-application) · [Try the demo](#try-the-demo) · [Read the measurements](#what-the-speed-test-measured) · [Install on Windows](#run-on-another-windows-computer) · [Developer guide](DEVELOPMENT.md)

## What problem does this solve?

Imagine receiving 10,000 applications in the morning. A few photos are missing. One applicant's date of birth is in the future. A signature box contains a photograph. In another record, the PAN written in the application differs from the one in the supplied QR information.

Checking one row at a time takes effort and makes errors easy to miss. This program checks the same rules for each row, records the reason for a problem and produces a shorter list for a human reviewer. A batch is simply a group of applications processed together.

## Follow one application

Suppose a fictional application has the name **ROHAN SHARMA**. For an individual record, the fifth PAN character should match the surname initial **S**. If the supplied number has **R** in that position, the program reports `ERR_PAN_SURNAME_MISMATCH`. An operator can look up the original form and correct the source. The software never guesses a replacement PAN.

If the text is consistent, the program looks for the linked photograph and signature. A missing photo stops that row. A qualifying photo reaches the face detector. Finding two faces sends the row for review. Other rows can continue even if this one has a problem.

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
