# GPU benchmark on the configured laptop

Use **Service Control.cmd** option 3 to measure the persistent GPU service. It uses real YuNet and Intel retail ONNX models on three synthetic 10,000-row batches. [Service results](SERVICE.md) and [model licensing](MODEL-LICENSES.md) describe the measurements.

**Benchmark GPU 10000.cmd** creates separate sessions for one cold and three warm runs on one synthetic fixture. Use `--original` to test the cartoon fixture. That fixture may fail the face check and skip classification. The standard batch uses variations of the same averaged face from the locally installed scikit-image test set. The standalone launcher writes temporary CSVs, verifies record IDs and inference counts and exits. It does not send data to a printer. Results from the retired model pair in `gpu-results.txt` are historical.

## Environment and fixtures

The configured laptop has an isolated GPU runtime package in `.venv-gpu` alongside the existing Python packages. The measured device is an RTX 3050 Laptop GPU with 6 GB of VRAM. It uses ONNX Runtime GPU 1.32.0, CUDA 13.0 and cuDNN 9.14. ONNX Runtime profiling verified CUDA convolutions for both replacements.

On another machine, install the dependencies from `pan_validator/requirements.txt` in a Python 3.11 environment, replacing the CPU runtime with a [compatible GPU runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) when using CUDA. Install scikit-image to generate the optional synthetic fixtures. The portable ZIP includes the four converted ONNX models and their license notices. It omits the virtual environments and large synthetic batches.

Create only the missing fixtures. The generator requires a fresh destination.

```powershell
.\.venv-gpu\Scripts\python.exe -m pan_validator.generate_mock_batch .bench\BATCH_10000 --count 10000 --valid-only --packed
.\.venv-gpu\Scripts\python.exe -m pan_validator.face_fixture .bench\BATCH_10000 .bench\BATCH_FACE_10000
.\.venv-gpu\Scripts\python.exe -m pan_validator.face_fixture .bench\BATCH_10000 .bench\BATCH_SERVICE_1 --variant 1
.\.venv-gpu\Scripts\python.exe -m pan_validator.face_fixture .bench\BATCH_10000 .bench\BATCH_SERVICE_2 --variant 2
```
