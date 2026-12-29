# CompMVR-TensorRT

[CompMVR](https://github.com/mchaewon/CompMVR) (SIGGRAPH Asia 2026, one-step diffusion 기반 압축 다시점 영상 복원)을 **ONNX → TensorRT FP16**으로 변환해 추론을 가속하고, 논문 testset(Free)에서 화질과 시점 간 일관성이 유지되는지 검증한 코드입니다.

- 이 저장소에는 **스크립트만** 있습니다. 모델 코드와 가중치는 원본 CompMVR 저장소를 사용합니다.
- 결과 요약: Free testset에서 PyTorch FP16 대비 **5.7~6.2배** 빨라졌고, PSNR 차이는 **0.001 dB 이하**, LPIPS·DISTS·MEt3R은 사실상 같습니다.

## 결과 (Free testset)

- 데이터: 코덱 4종(AV1, AVC, HEVC, VP9) × QP 2개(27, 42) × 7개 장면, 56개 시퀀스, 11,184 프레임
- 평가 방식: 원본 저장소 `scripts/inference.py`와 같은 규칙. 압축 영상과 GT는 8의 배수 크기로 리사이즈하고, AdaIN 색 보정을 적용합니다. 장면별 평균을 낸 뒤 그 값들을 다시 평균합니다.
- 환경: NVIDIA RTX 6000 Ada (48 GB), driver 570.172, PyTorch 2.0.1+cu117, TensorRT 10.7

### 화질

↑는 높을수록, ↓는 낮을수록 좋습니다.

| | PSNR↑ | MS-SSIM↑ | LPIPS↓ | DISTS↓ | NIQE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP16 | 23.8600 | 0.8964 | 0.2835 | 0.0916 | 3.2949 | 68.4765 | 0.4383 | 0.6802 |
| TensorRT FP16 | 23.8591 | 0.8964 | 0.2835 | 0.0916 | 3.3011 | 68.4782 | 0.4384 | 0.6819 |
| 차이 | −0.0009 | 0 | 0 | 0 | +0.0062 | +0.0017 | +0.0001 | +0.0017 |

PyTorch FP16 출력과 TensorRT FP16 출력을 직접 비교한 PSNR은 **52.15 dB**입니다.

<details>
<summary>QP별, 코덱별 결과</summary>

| 조건 | 방법 | PSNR↑ | MS-SSIM↑ | LPIPS↓ | DISTS↓ | NIQE↓ | MUSIQ↑ | MANIQA↑ | CLIPIQA↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QP27 | PyTorch FP16 | 23.9293 | 0.9075 | 0.2259 | 0.0694 | 3.2700 | 69.3181 | 0.4621 | 0.7103 |
| QP27 | TensorRT FP16 | 23.9284 | 0.9075 | 0.2259 | 0.0694 | 3.2754 | 69.3173 | 0.4621 | 0.7116 |
| QP42 | PyTorch FP16 | 23.7908 | 0.8854 | 0.3411 | 0.1138 | 3.3198 | 67.6348 | 0.4145 | 0.6501 |
| QP42 | TensorRT FP16 | 23.7899 | 0.8854 | 0.3411 | 0.1138 | 3.3268 | 67.6391 | 0.4147 | 0.6522 |
| AV1 | PyTorch FP16 | 23.4288 | 0.8990 | 0.2844 | 0.0931 | 3.2990 | 69.0527 | 0.4481 | 0.6899 |
| AV1 | TensorRT FP16 | 23.4278 | 0.8990 | 0.2844 | 0.0931 | 3.3037 | 69.0548 | 0.4482 | 0.6915 |
| AVC | PyTorch FP16 | 23.2171 | 0.8808 | 0.3091 | 0.1031 | 3.2722 | 67.7713 | 0.4325 | 0.6661 |
| AVC | TensorRT FP16 | 23.2161 | 0.8808 | 0.3091 | 0.1031 | 3.2783 | 67.7736 | 0.4327 | 0.6679 |
| HEVC | PyTorch FP16 | 25.4083 | 0.9073 | 0.2717 | 0.0849 | 3.3479 | 68.1543 | 0.4234 | 0.6714 |
| HEVC | TensorRT FP16 | 25.4076 | 0.9073 | 0.2718 | 0.0850 | 3.3575 | 68.1550 | 0.4234 | 0.6734 |
| VP9 | PyTorch FP16 | 23.3860 | 0.8987 | 0.2687 | 0.0852 | 3.2604 | 68.9276 | 0.4493 | 0.6933 |
| VP9 | TensorRT FP16 | 23.3851 | 0.8987 | 0.2687 | 0.0852 | 3.2650 | 68.9294 | 0.4493 | 0.6947 |

</details>

### 시점 간 일관성 (MEt3R)

[MEt3R](https://github.com/mohammadasim98/met3r)은 MASt3R 백본으로 두 시점 사이의 일관성을 측정하는 지표이며, 낮을수록 좋습니다. 연속 프레임 쌍마다 계산했고, 입력은 긴 변 512의 원본 비율입니다.

| 조건 | PyTorch FP16 | TensorRT FP16 | 차이 |
|---|---:|---:|---:|
| 전체 | 0.1420 | 0.1420 | 0 |
| QP27 | 0.1252 | 0.1252 | 0 |
| QP42 | 0.1588 | 0.1588 | 0 |
| AV1 | 0.1376 | 0.1376 | 0 |
| AVC | 0.1497 | 0.1497 | 0 |
| HEVC | 0.1445 | 0.1445 | 0 |
| VP9 | 0.1361 | 0.1361 | 0 |

코덱 × QP 8개 조건에서도 차이는 최대 0.0001입니다.

### 속도

4-view 묶음 하나를 처리하는 시간입니다.
- PyTorch: 입력이 GPU에 올라간 상태에서 `torch.cuda.synchronize()`로 잰 시간입니다. 해상도별 중앙값이며, warm-up용 첫 묶음은 제외했습니다.
- TensorRT: `trtexec`로 잰 엔진별 GPU 연산 시간의 합입니다.

| 입력 해상도 | 엔진 크기 (패딩) | PyTorch FP16 | TensorRT FP16 | 속도 향상 | fps |
|---|---|---:|---:|---:|---|
| 728×464, 744×496 | 768×512 | 2,229 ms | 360.5 ms | **6.18배** | 1.8 → 11.1 |
| 944×512 | 960×512 | 2,729 ms | 479.8 ms | **5.69배** | 1.5 → 8.3 |

## 주요 작업

- **프로파일링**: 단계별 latency와 VRAM을 측정해 병목을 찾았습니다. VAE decoder가 전체의 40%를 차지했고, view attention은 해상도의 제곱으로 늘어났습니다.
- **PyTorch 최적화**: view attention의 SDPA 교체, LoRA 병합, CPE FP16 적용, cuDNN benchmark를 적용했습니다. 512 기준 1.40 s → 1.07 s, 최대 메모리 13.0 → 4.9 GB입니다.
- **ONNX export**: diffusers attention이 만드는 7.8 GB 상수 때문에 2 GB protobuf 한계에 걸리는 문제를, attention processor를 교체해 해결했습니다. UNet 그래프가 12 GB → 4 GB로 줄었습니다. 해상도와 batch를 가변으로 하는 dynamic 그래프로 export했습니다.
- **TensorRT FP16**: fused MHA가 적용된 것을 확인했습니다. 원본 모델의 UNet 타일링과 Gaussian 블렌딩은 numpy로 똑같이 재현했습니다.
- **INT8 검토**: ModelOpt PTQ로 블록별 민감도를 분석했습니다. VAE가 양자화에 민감해서(전체 INT8 적용 시 27 dB) FP16을 최종 설정으로 정했습니다.
- **고해상도 처리**: 1600×1200에서 VAE attention 크기가 int32 인덱스 한계(2³¹)를 넘는 문제가 있었습니다. 결과를 바꾸지 않도록 VAE를 2장씩 나눠 처리해 해결했습니다.

## 환경 설정

### 1. 코드 준비

```bash
git clone https://github.com/mchaewon/CompMVR.git
git clone https://github.com/mchaewon/CompMVR-TensorRT.git
cp CompMVR-TensorRT/scripts/* CompMVR/scripts/
cd CompMVR
```

다음 파일들은 원본 저장소 README대로 준비합니다.
- `model_zoo/stable-diffusion-2-1-base`
- `checkpoints/CPE.pth`
- `checkpoints/CompMVR.pkl`
- testset (`dataset/testset/<codec>/<QP>/Free/<scene>/`, `dataset/testset/GT/Free/<scene>/`)

원본 저장소의 `vaehook.py`는 상대 import 때문에 스크립트에서 import되지 않습니다. 한 줄만 고치면 됩니다.

```bash
sed -i 's/from \.\.\.diffusion\.my_utils import devices/from diffusion.my_utils import devices/' \
  diffusion/my_utils/vaehook.py
```

### 2. 컨테이너

| 컨테이너 | 용도 | 구성 |
|---|---|---|
| CompMVR (PyTorch) | 프로파일링, ONNX export, PyTorch 추론, 화질 지표 | 원본 저장소 환경(PyTorch 2.0.1, diffusers 0.25.0) + `pip install onnx onnxruntime pyiqa` |
| TensorRT | 엔진 빌드, TensorRT 추론 | `nvcr.io/nvidia/tensorrt:24.12-py3` (TensorRT 10.7) + `pip install polygraphy pillow` (INT8 검토 시 `nvidia-modelopt[onnx]` 추가) |
| MEt3R (선택) | 시점 간 일관성 측정 | `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel` + `bash scripts/setup_met3r.sh` |

세 컨테이너 모두 같은 CompMVR 폴더를 `/CompMVR`로 마운트합니다.

```bash
docker run -dit --gpus all --name compmvr_trt --shm-size 16g \
  -v "$(pwd)":/CompMVR nvcr.io/nvidia/tensorrt:24.12-py3 bash
docker exec -it compmvr_trt bash -c "pip install polygraphy pillow"
```

MEt3R은 torch 2.1 이상과 pytorch3d가 필요해서 컨테이너를 따로 씁니다. `setup_met3r.sh`는 torch 버전을 고정하고, pytorch3d와 FeatUp을 설치된 torch에 맞춰 빌드합니다.

## 실행 방법

아래 `MODEL` 인자는 모든 PyTorch 명령에서 공통으로 씁니다.

```bash
MODEL="--pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r"
DATA="--testset_root ./dataset/testset --dataset Free"
```

| 단계 | 컨테이너 | 명령 |
|---|---|---|
| 1. 프로파일링 (선택) | CompMVR | `bash scripts/profile.sh`, `bash scripts/profile_repeat.sh` |
| 2. ONNX export + 검증 | CompMVR | `bash scripts/export_dynamic.sh` |
| 3. TensorRT 엔진 빌드 | TensorRT | `python scripts/trt_build_eval.py --prec fp16 $DATA` |
| 4-a. PyTorch 복원 | CompMVR | `PYTHONPATH=. python scripts/torch_eval.py $MODEL $DATA --method pytorch_fp16` |
| 4-b. TensorRT 복원 | TensorRT | `python scripts/trt_eval.py --engine_dir trt_engines/eval/fp16 --method trt_fp16 $DATA` |
| 5. 화질 지표 | CompMVR | `PYTHONPATH=. python scripts/eval_metrics.py $DATA --methods compressed,pytorch_fp16,trt_fp16 --nr` |
| 6. 속도표 | 아무 곳 | `python scripts/speed_table.py --eval_root results/eval_Free` |
| 7. MEt3R (선택) | MEt3R | `python scripts/met3r_eval.py $DATA --methods gt,compressed,pytorch_fp16,trt_fp16` |

- 결과는 `results/eval_Free/`에 저장됩니다. 지표는 `metrics/`, MEt3R은 `met3r/`, 속도표는 `speed.csv`에 있습니다.
- TensorRT 엔진은 빌드한 GPU와 TensorRT 버전에 묶여 있어서, 각자의 환경에서 3단계로 빌드해야 합니다.
- 짧게 시험하려면 4단계에 `--codecs HEVC --qps 27 --max_chunks 2`를 붙이세요.
- 그 밖의 스크립트:
  - 512 고정 크기 엔진과 보고서: `export_onnx.sh`, `trt_build.sh`, `trt_verify.py`, `trt_report.py`
  - 정밀도 비교: `compare_precision.py`
  - INT8 검토: `make_calib.py`, `quantize_int8.py`, `int8_sensitivity.py`

## 스크립트 구성

| 파일 | 내용 |
|---|---|
| `profile_modules.py`, `opt_patches.py`, `profile*.sh`, `summarize_repeats.py`, `check_equivalence.py` | 단계별 프로파일링, PyTorch 최적화, 출력 동일성 확인 |
| `export_attention.py`, `onnx_utils.py`, `export_onnx.py`, `export_*.sh`, `verify_onnx.py` | 모델을 4개 부분(CPE, VAE encoder, UNet, VAE decoder)으로 나눠 ONNX export, ONNX Runtime 검증 |
| `trt_build.sh`, `trt_verify.py`, `trt_report.py`, `compare_precision.py` | TensorRT 엔진 빌드, 정확도 검증, layer fusion 보고서 |
| `make_calib.py`, `quantize_int8.py`, `int8_sensitivity.py` | INT8 PTQ와 블록별 민감도 분석 |
| `eval_common.py`, `torch_eval.py`, `trt_build_eval.py`, `trt_eval.py` | 데이터셋 전체 복원 (PyTorch / TensorRT, 해상도별 엔진) |
| `eval_metrics.py`, `speed_table.py`, `met3r_eval.py`, `setup_met3r.sh` | 화질 지표, 속도표, MEt3R |

## License

이 저장소의 스크립트는 MIT License입니다. CompMVR 모델 코드와 가중치, Stable Diffusion 2.1 가중치는 각각의 원본 라이선스를 따릅니다.
