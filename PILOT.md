# CPU pilot and service results

## Measured on 10,000 FairFace photos

The updated Windows service ran three warm validation passes, one unadjusted comparison and three separate all-photo passes on each device. These are repeated runs of the same 10,000 distinct image files. The sample uses FairFace's annotated Indian category and age bins starting at 20. Nationality and identities are unverified. Signatures and application fields were generated.

| Workload | CPU, seconds | GPU, seconds |
| --- | --- | --- |
| Validation, all rows reconciled | 7.50 / 7.35 / 7.25 | 3.58 / 3.24 / 3.10 |
| Both models on every photo | 8.78 / 8.98 / 9.34 | 3.69 / 3.68 / 3.91 |
| Entire evaluation request including setup and seven passes | 75.65 | 43.95 |

The [CPU results](pilot-cpu.json) use CPUExecutionProvider for both sessions. The [GPU results](pilot-gpu.json) use CUDAExecutionProvider with padded 64-image inputs. CPU validation uses four media workers, two prefetched banks and four ONNX threads. The all-photo pass uses two additional JPEG readers and bypasses quality screening and CSV export. Validation includes integrity and quality checks, inference on eligible images, CSV publication and ID verification. Timings exclude startup, preparation and service queue time. The two workloads are measured separately.

The [203-image calibration](calibration.json) used the remaining image hashes outside the prior 10,000-image test. The 10,000 images had been benchmarked previously. The fit used regularized logistic regression on the original model scores. The detector crop with no added margin had the lowest calibration loss. The aligned-image test uses a separate fitted adjustment. YuNet detected at least one face in 98.84% of photos. There are no reference boxes for measuring localization.

* CPU agreement with binary annotations on all 10,000 rose from 88.03% to 88.99%. Female-labeled agreement rose from 79.66% to 86.73%. Male-labeled agreement fell from 95.45% to 91.00%. Do not use gender predictions to reject applications.
* With the same tuned quality checks on both CPU comparisons, classifier agreement rose from 87.25% to 88.44% on the 8,155 eligible detected crops. The original checks had passed 6,597 through classification. More photos passed because thresholds changed. Quality accuracy is unknown.
* The pilot uses brightness 40–215 and Laplacian variance at least 50. Standard checks remain 55–230 and 80. Thresholds were chosen using artificially darkened, brightened and blurred copies of the 203 calibration photos. They caught 202, 182 and 191 of 203 respective artificial defects. Obtain human print-quality labels and test on authorized application photos before adopting these limits.

## Offline pilot

Use an isolated Python 3.11 environment. The CPU archive includes the FP32 models and their license notices. Install dependencies from an approved package source. On Windows use the following commands from the extracted directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pan_validator/requirements-cpu.txt
.\.venv\Scripts\python.exe -m pan_validator.pilot --check
.\.venv\Scripts\python.exe -m pan_validator.pilot D:\Private\BATCH_A D:\Private\BATCH_B --output D:\Private\Review --calibrated
```

* Supply authorized, decrypted indexed batches with a master table, manifest, per-file hashes, byte offsets and media.pack. The pilot refuses synthetic and FairFace evaluation markers. Use access-controlled storage outside synced folders. Only trusted operators should have write access to inputs, the software and the output directory.
* The pilot checks both model hashes and warms CPU sessions once per invocation. Omit `--calibrated` to use standard settings. Name-based advice is disabled unless an approved local JSON dictionary is supplied with `--names`. The bundled demo dictionary is for synthetic tests.
* Each verified batch creates a unique review folder with pending_review.csv, quarantine_report.csv and summary.json. The command stops with exit code 2 on failure. Previously completed batches remain. The pilot performs no automatic printing or identity verification. Review results manually, apply local retention rules and test performance on deployment hardware.
* The separate Windows service still restricts submitted batches to synthetic fixtures. Its built-in evaluation only accepts the pinned local FairFace files. From the full project, choose C or G in Service Control to repeat it. CPU is on demand. The sign-in GPU service remains enabled.

FairFace by Kimmo Karkkainen and Jungseock Joo, 2021, [CC BY 4.0](https://github.com/joojs/fairface#data). Images were sampled, resized and temporarily degraded for calibration. No FairFace photos are bundled. The license does not establish individual consent for commercial identity processing.
