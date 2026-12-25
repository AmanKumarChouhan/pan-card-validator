# PAN Validator Windows service

The updated service runs the calibrated pilot profile and pads partial CUDA batches. **C** and **G** in Service Control run the pinned FairFace test on CPU or GPU and save aggregate measurements in `pilot-cpu.json` or `pilot-gpu.json`. This requires the local dataset and PyArrow. Ordinary batch submission remains synthetic-only. For private offline review use the [CPU pilot](PILOT.md).

**This is a per-user Windows background process.** On the benchmark laptop the “PAN Validator Research” shortcut starts GPU mode at sign-in. A fresh clone installs no shortcut. Sign-out or shutdown ends the process. Reinstall the shortcut after moving the project or replacing its Python environment.

## Using the service

On the benchmark laptop double-click **Service Control.cmd** from the project folder. This menu uses the local `.venv-gpu` environment. For a fresh CPU installation use the [README commands](README.md#run-on-another-windows-computer) and the CPU environment directly. The optional evaluation requires the separate dataset.

| Option | Action |
| --- | --- |
| 1 | Check CPU and GPU status, process IDs, provider names and counts |
| 2 or 4 | Load the GPU or CPU models and keep them ready |
| 3 or 5 | Start the selected backend if needed and send three distinct 10,000-record jobs |
| 6 or 7 | Stop the GPU or CPU instance and release its resources |
| 8 or 9 | Disable automatic startup or enable GPU startup at sign-in |
| 0 | Close the menu while leaving active services running |

Use options 8 and 6 together to disable startup and stop the running GPU instance. Running the CPU benchmark leaves the CPU instance available until you stop it. To use only the CPU at future sign-ins, run `.\service-startup.ps1 -Device cpu` in PowerShell from the project directory and stop any active GPU instance. A shortcut change takes effect at the next sign-in.

The example below submits an existing synthetic batch and checks the status. Each successful job returns its own output directory under `output-service`. Only consume a result after the client reports success.

```powershell
$py = ".\.venv-gpu\Scripts\python.exe"
& $py -m pan_validator.service status --device gpu
& $py -m pan_validator.service submit BATCH_FACE_10000 --device gpu
& $py -m pan_validator.service benchmark --device cpu
& $py -m pan_validator.service stop --device cpu
```

Only indexed, synthetic batches in `.bench/BATCH_*` are accepted by the submit command. The separate evaluate command takes no client-supplied path. See [model licensing and limitations](MODEL-LICENSES.md). The service has no printer connection. Keep applicant data outside the repository. The [offline CPU pilot](PILOT.md) is a separate review workflow.

## Background operation

One process per backend owns the ONNX sessions and a persistent pool of image workers. A per-user lock prevents duplicate instances. A local file queue under `%LOCALAPPDATA%\PANValidator\v1` accepts one job at a time per backend, with no network port. Each new process uses a fresh queue. If interrupted, check its status and resubmit incomplete work. The service does not replay old requests. A startup failure writes `startup-error.txt` in the backend directory.

Workers open and release the selected pack in blocks. Two shared buffers let workers prepare the next group of images during inference. The service uses batches of 64 with a 128×128 YuNet detector and 62×62 Intel retail classifier. The GPU uses FP16 with six media workers. CPU uses FP32 with four media workers and four inference threads. Both receive BGR byte inputs. The model loader verifies the requested execution provider. The status command identifies the loaded model pair.

## Historical synthetic results before calibration

| 10,000-row batch | Core i5-13450HX CPU | RTX 3050 6 GB Laptop GPU |
| --- | ---: | ---: |
| B20261225_01 | 9.2975 s | 3.0195 s |
| SERVICE_01 | 8.9973 s | 3.0670 s |
| SERVICE_02 | 9.4338 s | 2.9673 s |
| **Median** | **9.2975 s** | **3.0195 s** |

The timer starts when the client submits a request to the ready service and ends when it receives the reply. This includes queue wait, JPEG and hash checks, rule checks, both models, CSV publication and ID verification. Initial model and worker preparation took 3.324 seconds on CPU and 8.346 seconds on GPU separately. Client startup, creating the packed inputs and an independent field-by-field comparison were outside the request timer.

Each device processed three distinct master files and media packs, with all requests served by one process per device. Each batch ran 20,000 detector inputs and 10,000 classifier inputs. All 15 fields of every output record matched its source in order. No warnings or errors occurred. Thresholds of 0.85 face confidence and 0.30 suppression IoU were selected after inspecting synthetic fixture scores. The previous model gave advisory warnings on these same fixtures. Differences in classifier confidence are not evidence of improved accuracy.

The photos vary scale, position and intensity around one averaged face. The same signatures occur across batches. These are throughput checks on synthetic data. They do not establish accuracy, worst-case runtime, suitability for real applicants or compliance. The [verified run data](open-model-results.json) include model hashes and batch identifiers. [Earlier timings](service-results.json) used different weights and are retained for historical comparison.

## Recreating the extra batches

If the original synthetic fixtures are already present, the following commands generate only the two additional batches. Existing destinations are protected.

```powershell
.\.venv-gpu\Scripts\python.exe -m pan_validator.face_fixture .bench\BATCH_10000 .bench\BATCH_SERVICE_1 --variant 1
.\.venv-gpu\Scripts\python.exe -m pan_validator.face_fixture .bench\BATCH_10000 .bench\BATCH_SERVICE_2 --variant 2
```
