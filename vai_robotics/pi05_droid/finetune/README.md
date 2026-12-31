# 텔레옵 시연으로 파인튜닝하고 RETAIN으로 병합하기

텔레옵으로 시연을 녹화하고, 공개 `pi05_droid`를 파인튜닝한 뒤, [RETAIN](https://arxiv.org/abs/2512.08333)으로 원래 가중치와 섞어 UR5e에서 실행한다. 모든 명령은 저장소 루트에서 실행한다. 아래에서 `finetune`은 다음 명령을 줄인 것이다.

```bash
alias finetune="$PWD/vai_robotics/pi05_droid/.venv/bin/python -m vai_robotics.pi05_droid.finetune"
alias pi05-ur5e="$PWD/vai_robotics/pi05_droid/.venv/bin/python -m vai_robotics.pi05_droid.ur5e"
```

| 단계 | 명령 | 결과 |
| --- | --- | --- |
| 1. 녹화 | `teleop --for-pi05` | `datasets/ur5e/real/…` (LeRobot v3, 50 Hz) |
| 2. 변환 | `pi05-ur5e convert` | 학습 데이터 (LeRobot v2.1, 15 Hz) |
| 3. 학습 | `finetune train` | `checkpoints/pi05_droid/<이름>/<스텝>` |
| 4. 병합 | `finetune merge` | `checkpoints/pi05_droid/<이름>-…`, 실행할 수 있는 모델 |
| 5. 비교 | `finetune evaluate` | 시연에 대한 예측 오차 |
| 6. 실행 | `pi05-ur5e real --model <이름>` | 실행 기록에 모델과 α가 남는다 |

## 1. 녹화

텔레옵 환경에 카메라 드라이버를 한 번 설치한다.

```bash
conda activate ri_motion_v5_py312
pip install pyrealsense2==2.56.5.9235
```

```bash
python -m vai_robotics.ur5e.teleop --backend real --input quest --quest-host <PC 주소> \
  --robot-ip <UR 주소> --gripper-ip <Compute Box 주소> \
  --for-pi05
```

`--for-pi05`는 시연할 때의 조건을 정책을 실행할 때와 같게 맞춘다. USB RealSense 두 대, 손목 노출, 시작 자세, 파지력을 [experiment.toml](../experiment.toml)에서 읽고 그리퍼는 110 mm까지 연다. 녹화 방법은 [시연 데이터셋 기록](../../ur5e/README.md#시연-데이터셋-기록)과 같다.

Quest로 녹화하면 카메라 영상, 로봇의 3D 모습과 녹화 버튼이 한 창에 나온다. 3D 화면은 끌어서 돌리고, 영상은 두 번 클릭하면 크게 본다. 로봇을 움직이지 않는 **DRY RUN**으로 시작하며, 녹화하려면 오른쪽 위에서 **REAL RUN**으로 바꾼다.

| 동작 | 버튼 | Quest |
| --- | --- | --- |
| 녹화 시작, 저장 | 녹화 시작, 저장 | 왼손 X |
| 버리기 | 버리기 | 왼손 Y |
| 시작 자세로 이동 | 시작 자세로 이동 | 오른손 A |

저장하면 로봇이 시작 자세로 자동으로 돌아간다. 돌아가기 전에 그리퍼를 먼저 연다. 영상이 0.5초 넘게 오지 않으면 화면에 "영상이 끊겼습니다"가 표시된다. 카메라가 끊기면 어느 카메라가 문제인지와 **카메라 다시 연결** 버튼이 나온다. 2초마다 자동으로 다시 연결하므로 창을 닫지 않아도 된다. 버튼은 바로 시도하면서 카메라도 재시작한다. USB에 잡히지 않는 카메라는 케이블을 다시 꽂아야 한다. 녹화 중에 끊기면 그 시연은 저장되지 않는다.

- **태스크 바꾸기**에서 녹화할 태스크를 고르거나 새로 입력한다. 모델이 배우는 지시문이므로 실행할 때도 같은 영어 문장을 쓴다. `--record-task`로 처음 태스크를 정해 둘 수 있다. SpaceMouse로 조작할 때는 창에서 고를 수 없으므로 꼭 필요하다.
- 태스크마다 `datasets/ur5e/real/<태스크>/eef-delta-position`에 따로 저장한다. 프로그램을 다시 켜도 같은 태스크에 이어서 추가된다. 지시문은 시연마다 함께 저장한다.
- **시작 자세(A 버튼)로 돌아간 뒤 녹화를 시작한다.** 가상 Panda의 위치를 이 자세를 기준으로 정하므로, 관절 하나라도 2° 넘게 벗어나 있으면 녹화를 시작하지 않는다.
- 실패한 시연은 Y 버튼으로 버린다. 이미 저장했다면 다음 단계에서 번호로 뺀다.
- RETAIN 논문은 과제마다 50~100개를 썼다. 물체의 위치를 바꿔 가며 녹화한다.

## 2. 변환

```bash
pi05-ur5e convert --source datasets/ur5e/real/put-the-green-pepper-in-the-steel-pot/eef-delta-position \
  --output datasets/pi05_droid/pepper --skip-episodes 3 7
```

- 태스크마다 따로 변환한다. 학습할 때 `--data`에 여러 개를 줄 수 있고, `--holdout-episodes`는 태스크마다 마지막 시연을 떼어 놓는다.
- 앞뒤의 멈춘 구간을 잘라낸다. 중간에 멈춘 구간은 남긴다.
- 시작 자세에서 2° 넘게 벗어나 시작한 시연은 거부한다. 다른 자세에서 모은 데이터는 `--start-joints-deg`로 그 자세를 지정한다.
- `too low`는 TCP가 그 순간의 그리퍼 폭에서 허용하는 최저 높이([experiment.toml](../experiment.toml)의 `min_z_mm`과 `min_z_closed_mm`에서 계산. 손의 기울기는 넣지 않는다)보다 낮았던 스텝 수다. 실기에서는 목표가 잘리므로 정책이 그 동작을 따라 할 수 없다.
- 동작은 **DROID의 Franka에 같은 움직임을 시키는 명령**으로 기록한다([Franka의 반응](../README.md#franka의-반응)을 거꾸로 계산). 공개 모델도 명령을 출력하므로 두 모델의 가중치를 섞을 수 있고, 실행하는 코드도 같다.
- 에피소드마다 `too fast`를 표시한다. Franka가 낼 수 있는 것보다 빨라 동작이 잘린 스텝 수다. 많으면 더 천천히 시연한다.
- 손끝 거리(`fingertip_offset_mm`)와 yaw를 데이터와 모델에 함께 저장한다. 실기의 설정이 다르면 `real`이 실행을 거부한다.

DROID 공개 데이터를 섞는 셋업(`_co`)을 쓰거나 원래 능력이 남았는지 비교하려면 일부를 받는다. 에피소드당 약 30 MB, 7초가 걸린다.

```bash
finetune droid --episodes 200 --output datasets/pi05_droid/droid200
```

## 3. 학습

```bash
finetune train pepper-v1 --setup lora_language --data datasets/pi05_droid/pepper --holdout-episodes 5
```

| 셋업 | 학습하는 부분 | 데이터 | 이 PC (48 GB) |
| --- | --- | --- | --- |
| [lora_language](setups/lora_language.toml) | 언어 모델은 LoRA, 영상 인코더와 동작 전문가는 전체 | 시연 | 가능 |
| [lora](setups/lora.toml) | 언어 모델과 동작 전문가는 LoRA, 영상 인코더는 전체 | 시연 | 가능 |
| [no_language](setups/no_language.toml) | 언어 모델은 고정, 나머지는 전체 | 시연 | 가능 |
| [full](setups/full.toml) | 전체 (논문의 task-FT) | 시연 | 70 GB 이상 필요 |
| [lora_language_co](setups/lora_language_co.toml) | lora_language와 같음 | 시연 80%, DROID 20% | 가능 |
| [full_co](setups/full_co.toml) | 전체 (논문의 co-FT) | 시연 80%, DROID 20% | 70 GB 이상 필요 |

`_co` 셋업에는 `--pretrain-data datasets/pi05_droid/droid200`을 더한다. 새 셋업은 파일을 복사해 값을 바꾸고 `--setup`에 경로를 준다. 결과에 영향을 주는 값은 모두 파일에 있고, 학습한 모델에 그대로 기록된다.

- 셋업끼리는 학습하는 부분과 데이터만 다르다. 스텝 수와 학습률은 논문의 접시 과제(시연 약 100개) 값이다. 우리 데이터에 가장 좋은 값이라고 확인한 것은 아니며, LoRA에는 더 많은 스텝이 필요할 수 있다.
- **논문과 다른 점:** 논문은 π0-FAST와 π0로 실험했고 π0.5와 LoRA 병합은 다루지 않았다. 논문의 방식 그대로는 `full`, `full_co`다.
- `lora_language`는 이 PC에서 스텝당 약 5.5초, 1500스텝에 약 2시간 20분이 걸린다. 그동안 GPU를 거의 다 쓰므로 로봇을 함께 실행하지 않는다. 시작할 때 메모리가 부족하면 이유를 표시하고 멈춘다.
- 진행 상황은 `log.jsonl`에 남는다. `held_out_loss`는 빼 둔 시연의 손실이다. 학습 손실만 내려가고 이 값이 오르면 과적합이다.
- 500스텝마다 저장하고 마지막 것만 남긴다. 중단되면 같은 명령에 `--resume`을 붙인다. 마지막 저장부터 다음 데이터로 이어 가며, 12스텝 시험에서 중단하지 않은 학습과 가중치가 같았다. 중간 결과도 비교하려면 `--keep-every 500`을 쓴다.

## 4. RETAIN 병합

`병합 = (1 − α) × 학습 전 + α × 학습 후`. α가 1이면 학습 결과 그대로, 0이면 학습 전 모델이다.

```bash
finetune merge pepper-v1 --alpha 1                            # 병합하지 않은 비교 기준
finetune merge pepper-v1 --alpha 0.25 0.5 0.75                # 모든 부분
finetune merge pepper-v1 --alpha 0.25 0.5 0.75 --only-language  # 언어 모델만, 나머지는 학습 후 그대로
finetune merge jointpos-ft-1000 --alpha 0.25 --follow base    # 관절 위치 모델. 팔이 목표를 따라가는 방식은 원본을 따름
```

논문은 언어 모델만 병합해도 전체를 병합한 것과 비슷했다고 보고한다. 실기 실험에서는 α를 0.25, 0.5, 0.75 중에서 골랐다. 모델 하나에 약 13 GB와 40초~1분이 필요하다. `merge`를 거친 모델만 실행할 수 있다.

**과제를 차례로 배우기:** 병합한 모델에서 다음 과제를 학습하고 다시 병합한다(논문의 식 4). 병합할 상대는 학습을 시작한 모델로 자동으로 정해진다.

```bash
finetune train cup-v1 --base pepper-v1-alpha0.5 --setup lora_language --data datasets/pi05_droid/cup
finetune merge cup-v1 --alpha 0.5
```

## 5. 비교와 실행

```bash
finetune evaluate pi05_droid pepper-v1-alpha1 pepper-v1-alpha0.5 --data datasets/pi05_droid/pepper --holdout-episodes 5
finetune evaluate pi05_droid pepper-v1-alpha1 pepper-v1-alpha0.5 --data datasets/pi05_droid/droid200
```

`error_mm`은 8스텝 뒤의 손끝 위치가 시연과 얼마나 다른지, `demonstrated_travel_mm`은 그동안 시연이 움직인 거리다. 첫 줄은 새 과제를 배웠는지, 둘째 줄은 원래 능력이 남았는지를 본다. `_co` 셋업으로 학습에 쓴 DROID 데이터로 비교하면 결과가 좋게 나오므로, `--seed`를 바꿔 받은 것을 쓴다. 이 오차가 낮다고 과제에 성공하는 것은 아니다. **망가진 모델을 거르고 α의 범위를 좁히는 데만 쓰고 최종 비교는 실기로 한다.**

```bash
pi05-ur5e real --model pepper-v1-alpha0.5 --robot-ip <UR 주소> --gripper-ip <Compute Box 주소> --prompt "Put the green pepper in the steel pot"
```

`sim`, `shadow`에도 `--model`을 쓴다. RoboLab은 `python -m vai_robotics.pi05_droid serve --model <이름>`으로 켠 서버를 쓴다.

논문처럼 비교하려면 α는 배경이나 물체를 바꾼 장면 하나에서 고르고, 결과는 α를 고를 때 쓰지 않은 장면에서 잰다. 학습 전 모델, α = 1, 고른 α를 같은 장면과 같은 횟수로 시험한다.

`finetune list`는 셋업과 저장된 모델을 보여준다. 모델은 용량이 크고 Git에 올라가지 않으므로 쓰지 않는 것은 `checkpoints/pi05_droid`에서 지운다. 병합한 모델에서 이어서 학습했다면 그 모델은 남겨 둔다.
