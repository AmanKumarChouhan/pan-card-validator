# Bundled models and license notices

The deployed service uses the four ONNX files in [pan_validator/models/permissive](pan_validator/models/permissive). The CPU loads FP32, the GPU loads FP16. The local adapters and bundled model files do not load or incorporate InsightFace weights. The repository excludes historical research weights and local benchmark media.

## OpenCV YuNet face detector

- **Original** [face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Copyright © 2020 Shiqi Yu.
- **License** [MIT text included here](pan_validator/models/permissive/LICENSE-YUNET.txt). The [OpenCV model README](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/README.md#license) assigns MIT to all files in the directory. Keep the copyright and permission notice with copies or substantial portions.
- **Modifications** `yunet128_fp32.onnx` and `yunet128_fp16.onnx` have a dynamic batch dimension and a 128×128 BGR byte input. Unused landmark outputs were removed. The original detection heads remain. Both files carry modification notices.
- **Scope** An [open upstream question](https://github.com/opencv/opencv_zoo/issues/320) asks about training-data rights. The MIT grant covers the published model files. I found no separate confirmation of the full training-data chain. Review that issue before commercial identity-document deployment.

## Intel age-gender-recognition-retail-0013

- **Original** [Intel model specification, file checksums and license field](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/model.yml). Intel Corporation, Open Model Zoo. The [model documentation](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/README.md) specifies BGR inputs, a minimum object width of 62 pixels and class order.
- **License** [Apache License 2.0 text included here](pan_validator/models/permissive/LICENSE-INTEL.txt). Preserve the license, applicable attribution and notices, and mark modified files. Also review Intel's [human-rights use condition](https://github.com/openvinotoolkit/open_model_zoo#readme).
- **Modifications** `retail62_fp32.onnx` and `retail62_fp16.onnx` were exported from the published FP32 OpenVINO IR with dynamic batching and 62×62 BGR byte input. The conversion retains the two-class probability output, flattens it and removes the age branch. Both files carry modification notices. No age prediction is made.

These licenses permit commercial use subject to their terms, without a model royalty. They do not establish approval for a specific PAN workflow or provide permission to process personal data. Distribution of an application also requires review of its full dependency stack. The synthetic benchmark uses a composite of the local scikit-image LFW thumbnails, which are not bundled with the application. Do not distribute benchmark datasets as part of a commercial model package.

## Rebuild and verification

The exact source hashes are pinned in [prepare_open.py](pan_validator/prepare_open.py). The model files in this project are ready to run. Rebuilding requires ONNX and ONNX Runtime. For an independent reference check, use OpenVINO 2025.3.0 and OpenCV 4.11. The initial conversion used ONNX 1.21.0 and ONNX Runtime GPU 1.32.0.

The original files are cached locally in `.bench/open-weights`. For a new environment, place these three files there before running `python -m pan_validator.prepare_open`.

- [YuNet ONNX](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
- [Intel IR XML](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/age-gender-recognition-retail-0013/FP32/age-gender-recognition-retail-0013.xml)
- [Intel IR BIN](https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/age-gender-recognition-retail-0013/FP32/age-gender-recognition-retail-0013.bin)

The converter checks OpenCV's Git LFS SHA-256 and Intel's SHA-384 values before processing. The four output hashes are in [open-model-results.json](open-model-results.json).

On 72 reference inputs, detector counts agreed with OpenCV and classifier argmax results agreed with Intel OpenVINO. Maximum box-coordinate differences were 0.000023 pixels on CPU and 0.153 pixels on CUDA. Maximum absolute classifier probability differences were 0.00000042 and 0.000732 respectively. This checks conversion fidelity on those samples, not the classifier's suitability for identifying anyone.
