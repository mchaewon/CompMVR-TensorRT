# Jetson Orin Nano 8GB 배포

서버에서 만든 ONNX로 Jetson Orin Nano 8GB(JetPack 6.2, TensorRT 10.3)에서 엔진을 빌드하고, Free testset을 복원하면서 속도와 전력을 측정합니다. Jetson에서는 PyTorch 없이 TensorRT와 numpy만 사용합니다.

## 1. 서버

| 단계 | 명령 | 출력 |
|---|---|---|
| FP16 ONNX 변환 (TensorRT 컨테이너, `pip install onnx onnxconverter-common`) | `python scripts/onnx_to_fp16.py --src onnx_export/4xdynamic --dst onnx_export/4xdynamic_fp16` | `onnx_export/4xdynamic_fp16/` (UNet 4 GB → 2 GB) |
| (확인) FP16 ONNX로 엔진 빌드 | `python scripts/trt_build_eval.py --onnx_dir onnx_export/4xdynamic_fp16 --engine_root trt_engines/eval_w16 --testset_root dataset/testset --dataset Free --codecs HEVC --qps 42` | `trt_engines/eval_w16/fp16/` |
| (확인) 일부 복원 | `python scripts/trt_eval.py --engine_dir trt_engines/eval_w16/fp16 --onnx_dir onnx_export/4xdynamic_fp16 --method trt_fp16_w16 --testset_root dataset/testset --dataset Free --codecs HEVC --qps 42 --max_chunks 20` | `results/eval_Free/trt_fp16_w16/` |
| (확인) 기존 결과와 비교 | `python scripts/compare_outputs.py --out_root results/eval_Free --methods trt_fp16,trt_fp16_w16` | PSNR 50 dB 이상이면 통과 |
| Jetson용 묶음 | `bash scripts/jetson/pack.sh` | `jetson_bundle.tar` (스크립트, FP16 ONNX, HEVC QP42 Free 프레임과 GT) |

## 2. Jetson

묶음을 풀고(`mkdir -p ~/compmvr_tensorrt && tar -xf jetson_bundle.tar -C ~/compmvr_tensorrt`) 그 폴더에서 실행합니다. 빌드와 전체 복원은 오래 걸리고 중간에 `sudo`를 쓰므로 `tmux` 안에서 실행하는 것을 권장합니다.

| 단계 | 명령 | 출력 |
|---|---|---|
| 환경 준비 | `bash scripts/jetson/setup.sh` | pip·polygraphy 설치, 전원 모드 MAXN_SUPER, `jetson_clocks` |
| 엔진 빌드 (1~2시간) | `sudo -v && bash scripts/jetson/build.sh` | `trt_engines/eval/fp16/<해상도>/*.engine`, `timing.json` |
| 짧은 시험 | `MAX_CHUNKS=20 bash scripts/jetson/run.sh` | 80장 + 속도·전력 요약 |
| 전체 복원 (약 30분) | `bash scripts/jetson/run.sh` | `results/eval_Free/trt_fp16_orin/` (PNG, `timing.csv`, `power.log`) + 요약 |
| 결과 묶기 | `tar -cf orin_results.tar results/eval_Free/trt_fp16_orin trt_engines/eval/fp16/timing.json build.log` | `orin_results.tar` |

`build.sh`의 기본 설정(VAE 1장씩, 작업 공간 512 MB, 최적화 수준 1, 빌드 동안 swap 8 GB)은 Orin Nano 8GB에서 성공한 설정입니다. swap 없이 빌드하면 UNet 빌드가 메모리 부족으로 강제 종료됐습니다.

## 3. 다시 서버 (평가)

Jetson 결과는 서버의 TRT 결과 파일과 경로가 겹치므로 별도 폴더에 풉니다.

```bash
mkdir -p results/orin && tar -xf orin_results.tar -C results/orin
mv results/orin/results/eval_Free/trt_fp16_orin results/eval_Free/
python scripts/compare_outputs.py --out_root results/eval_Free --methods trt_fp16,trt_fp16_orin
PYTHONPATH=. python scripts/eval_metrics.py --testset_root ./dataset/testset --dataset Free \
  --codecs HEVC --qps 42 --methods compressed,trt_fp16,trt_fp16_orin --nr \
  --metrics_dir results/eval_Free/metrics_orin
```

`--metrics_dir`를 지정하지 않으면 Free 전체 결과가 있는 `results/eval_Free/metrics/`를 덮어씁니다.

## 4. 정리

`sudo nvpmodel -m <원래 모드>` (기본값: `grep "PM_CONFIG DEFAULT" /etc/nvpmodel.conf`), `swapon --show`로 빌드용 swap이 지워졌는지 확인, 작업 폴더 삭제 후 재부팅.
