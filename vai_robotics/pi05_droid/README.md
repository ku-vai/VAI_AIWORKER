# π0.5 DROID와 UR5e 사이의 동작 변환

[실행 노트북](ur5e/sim_pi05_droid.ipynb)에서 지시문을 바꾸고 UR5e의 전면·손목 영상과 관절 궤적을 확인할 수 있다. 기본 예제는 빨간 블록 위로 그리퍼를 옮기는 지시를 사용한다. 테이블, 블록, RG2 손가락에는 접촉과 파지력이 적용되어 블록을 밀거나 집어 들 수 있다.

모델 다운로드와 추론 서버는 `vai_robotics.pi05_droid`에서 실행한다. [UR5e 패키지](ur5e/)에는 시뮬레이션, 양방향 변환, 시연 데이터 변환과 실기 상태 읽기를 모았다. 기존 `-m vai_robotics.pi05_droid sim` 같은 실행 명령도 계속 사용할 수 있다.

## 설치와 실행

Linux x86_64에서 NVIDIA GPU와 OSMesa(우분투의 `libosmesa6`)를 준비하고 [uv](https://docs.astral.sh/uv/getting-started/installation/)를 사용한다. 모든 명령은 저장소 루트에서 실행한다. [pyproject.toml](pyproject.toml)이 Python 3.12와 의존성을 선언하고 [uv.lock](uv.lock)이 설치할 버전을 고정한다. 환경은 `vai_robotics/pi05_droid/.venv`에 생성한다.

```bash
uv sync --locked --project vai_robotics/pi05_droid
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid download
```

두 번째 명령은 공개 JAX 체크포인트와 토크나이저 21개 파일(약 12.43 GB)을 `.cache/pi05-droid/data/`에 저장하고 검증한다. 파일 크기와 SHA-256은 [assets.json](assets.json)에 고정했다. 같은 명령으로 중단된 파일을 이어받을 수 있고, 이미 받은 파일은 오프라인에서도 검증할 수 있다. 이미 설치와 다운로드를 마쳤으면 아래 시뮬레이션부터 실행한다.

```bash
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.ur5e sim \
  --chunks 4 --prompt "Move the gripper above the red block." \
  --output "logs/ur5e/pi05-$(date +%Y%m%d-%H%M%S)"
```

`sim`은 기본적으로 같은 프로세스에서 모델과 MuJoCo를 실행한다. 처음에는 모델 로드와 JAX 컴파일에 시간이 걸린다. 기본 렌더러는 OSMesa이며 GPU 렌더링을 선택하려면 명령 앞에 `MUJOCO_GL=egl`을 붙인다.

### MuJoCo 창에서 동작 보기

```bash
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.ur5e sim --viewer --chunks 38
```

`--viewer`를 지정하면 데스크톱에 MuJoCo 창이 열린다. 창에서 마우스로 시점을 바꿔도 정책 입력 영상은 그대로 유지된다. `LIVE` 구간에는 추론하면서 움직이는 팔과 RG2를 보여준다. 추론이 끝나면 모델을 해제하고, 창에서 같은 궤적을 15 Hz로 반복 재생한다. `REPLAY` 중 `P` 키나 **PAUSE**로 일시정지하거나 재생할 수 있다. 창을 닫으면 재생을 종료한다. 추론 중 창을 닫으면 시뮬레이션도 중지되지만, `--output`을 지정했다면 남은 구간을 창 없이 계속 녹화한다.

CLI에서 `--viewer`를 생략하면 창 없이 실행한다. [노트북](ur5e/sim_pi05_droid.ipynb)은 데스크톱 화면이 있으면 기본으로 창을 연다. 원격 노트북에서는 커널을 실행하는 PC에 창이 열리며, 노트북 안에서 영상만 보려면 `SHOW_VIEWER = False`로 설정한다.

### 창에서 태스크를 입력하고 다시 실행하기

```bash
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.ur5e sim --interactive
```

`--interactive`는 모델을 한 번만 불러오고 창을 닫을 때까지 유지한다. 창 아래 입력줄에 지시문을 영어로 적고 `Enter`나 **RUN**을 누르면 팔, 그리퍼, 블록을 처음 위치로 되돌린 뒤 실행한다. 같은 지시문에서 다시 누르면 재실행한다. 정책은 매번 다른 난수로 동작을 만들기 때문에 결과가 조금씩 달라진다.

| 조작 | 동작 |
| --- | --- |
| `Enter`, **RUN**, **RUN AGAIN** | 처음 위치에서 실행. 실행 중에 `Enter`를 누르면 현재 지시문으로 다시 시작 |
| `Esc`, **STOP** | 정지 |
| 입력줄 클릭, `Ctrl+A` | 지시문 전체 선택. 이어서 입력하면 새 지시문으로 바뀜 |
| 왼쪽 드래그, 오른쪽 드래그, 휠 | 시점 회전, 이동, 확대 |

한 번에 최대 75회 추론(시뮬레이션 40초)하며 `--chunks`로 바꿀 수 있다. 끝나면 블록 중심이 처음보다 얼마나 올라갔는지 표시한다. `--output`을 지정하면 실행마다 `run-001`, `run-002` 폴더에 저장한다.

정책이 학습한 Panda의 앞쪽은 UR5e 베이스의 −X, 즉 180° 방향으로 고정되어 있다. [손목 카메라가 이 방향에 맞아야 한다](#방향-기준-yaw-180).

공개 체크포인트는 블록까지 다가가 밀기도 하지만 이 장면에서 들어 올린 적은 없다(2026년 12월 시험 22회 중 0회). 로봇과 그리퍼의 모양, 카메라 위치가 학습 데이터와 다른 점이 원인으로 보인다.

### 접촉 모델

[scene.py](ur5e/scene.py)가 공용 UR5e 장면에 관절로 움직이는 RG2, 테이블, 블록을 더한다. 공용 모델 파일은 바꾸지 않는다. 블록은 한 변 6 cm, 110 g이고 마찰 계수는 1.0이다. RG2는 데이터시트의 속도로 움직이며 이 블록을 최대 40 N으로 쥔다. 물체에 막히면 멈추고 실제 간격을 정책에 전달한다. 손끝은 닫힐수록 호를 그리며 아래로 내려간다. 110 mm에서 60 mm로 닫을 때 약 33 mm 내려간다.

실기 상태에서 시작하는 `shadow`에는 테이블과 블록을 넣지 않는다. 질량, 마찰, 접촉 강성은 실물에서 측정한 값이 아니므로 시뮬레이션의 파지 성공이 실기의 성공을 보장하지 않는다.

### 정책 입력 확인

MuJoCo 창 오른쪽 **POLICY INPUT**에는 OpenPI에 전달한 지시문, 두 RGB 영상, 가상 Panda의 J1~J7 관절각(rad), 그리퍼 닫힘 비율이 표시된다. 큰 3D 화면은 관람용이다. 오른쪽 영상은 추론 시점의 관측으로, 그 관측에서 예측한 동작을 실행하는 동안 유지된다. 기본 설정에서는 시뮬레이션 시간 기준으로 8/15초마다 갱신된다.

카메라 위치는 [rig.py](ur5e/rig.py)에서 정한다.

| 영상 | MuJoCo 카메라 설정 |
| --- | --- |
| FRONT | 베이스 기준 위치 (0.70, 0.97, 0.68) m에서 (−0.08, 0.26, 0.32) m를 보는 고정 카메라 |
| WRIST | 플랜지 기준 위치 (0.145, 0, 0.015) m에서 (0, 0, 0.255) m를 보며 팔과 함께 움직이는 카메라 |

각 320×240 영상을 224×168로 줄이고 위아래에 28픽셀씩 검은 여백을 넣어 224×224로 맞춘다. `sim --output`으로 저장하면 `observations/000001.png`부터 전면과 손목 입력이 한 쌍씩 저장된다. `trajectory.jsonl`의 `observation_image`, `panda_q_rad`, `gripper_position`, `prompt`로 해당 입력을 확인할 수 있다. 실기 상태를 읽는 `shadow`에서는 카메라 영상을 저장하지 않는다.

여러 지시를 비교하려면 별도 터미널에서 모델을 계속 실행해 둘 수 있다. 서버는 `127.0.0.1`에서만 대기한다. 클라이언트의 `--port`를 생략하면 모델을 새로 불러온다.

```bash
# 터미널 1
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid serve --port 8805
# 터미널 2
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.ur5e sim --port 8805 --chunks 4
```

- `--chunks`는 새로 관측하고 추론할 횟수다. 기본값은 1이고 `--interactive`에서는 75다. `real`은 `experiment.toml`의 값을 쓴다. 75회면 600스텝으로 OpenPI의 DROID 실행 코드와 같다. 매번 전체 15개 동작 중 앞쪽 `--horizon`개만 적용한다. 기본값은 8이다. 시뮬레이션 시간은 한 동작당 1/15초이며 추론 시간은 별도다.
- `--seed`는 정책이 동작을 뽑을 때 쓰는 난수의 시드다(`sim`, `shadow`, `real`). 생략하면 프로그램을 켤 때마다 새로 뽑아 터미널에 표시한다. 한 프로그램에서 다시 실행하면 난수가 이어진다. `--port`를 쓰면 서버의 난수를 따르므로 지정할 수 없다.
- `--output`은 새 디렉터리를 만든다. `simulation.mp4`는 왼쪽 전면, 오른쪽 손목의 시뮬레이션 영상이다. `trajectory.jsonl`에는 매 추론 시점의 UR5e 관절각, 그리퍼 폭, 가상 Panda 관절각, 원본 동작 15개, 적용한 TCP 목표, RG2 목표 폭(`rg2_targets_mm`), 시뮬레이션 관절각과 블록이 올라간 높이(`block_lift_mm`)를 기록한다. 관절각은 rad, TCP는 베이스 기준 xyz(m)와 회전 벡터(rad), 폭은 mm다. 옵션을 생략하면 파일을 저장하지 않는다.

## RoboLab-120에서 평가

[benchmarks](benchmarks/)는 이 저장소의 UR5e 세팅으로 [RoboLab](https://github.com/NVlabs/RoboLab) 과제를 실행한다. 장면, 지시문과 성공 판정은 RoboLab을 따른다. 카메라 배치, 제어 기준점과 yaw는 [SIM_RIG](ur5e/rig.py)에서 읽고, 홈 자세, RG2와 [움직이는 정도](#franka의-반응)도 위 MuJoCo 시뮬레이션과 같다. RoboLab 장면 49개의 물체 위치 중앙값이 빨간 블록 자리에 오도록 로봇을 놓으며 모든 과제에서 위치가 같다. `--robot franka`는 같은 체크포인트를 RoboLab 기본 로봇과 카메라로 실행한다. 이 Franka에는 아직 Franka의 반응을 적용하지 않아 목표를 모두 더해 움직이므로, 두 로봇의 결과를 그대로 비교하지 않는다.

먼저 저장소 루트에서 로봇 모델을 내보내고 정책 서버를 켠다.

```bash
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.benchmarks.export_urdf <새 디렉터리>
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid serve --port 8805
```

`vai_robotics`와 내보낸 디렉터리를 RoboLab 컨테이너에 복사하고 `PYTHONPATH`에 복사한 위치를 지정한다. 컨테이너는 호스트 네트워크를 사용해야 한다. RoboLab 저장소 루트에서 실행한다.

```bash
.venv/bin/python -m vai_robotics.pi05_droid.benchmarks.run_robolab --headless \
  --robot ur5e --urdf <복사한 디렉터리>/ur5e_rg2.urdf --task RubiksCubeTask BananaInBowlTask --num-runs 3
```

- 결과는 RoboLab의 `output/`에 저장된다. `--output-folder-name`으로 같은 이름을 지정하면 끝난 에피소드를 건너뛰고 이어서 실행한다. `--task`를 생략하면 설치된 과제를 모두 실행한다.
- UR5e가 가상 Panda로 따라갈 수 없는 자세가 되면 그 자리에서 정지하고 제한 시간이 지나 실패로 기록된다.
- 변환기가 Quest 입력 모듈도 불러온다. 컨테이너에 `VR_teleoperation`이 없으면 함께 복사한다.

## 7축 정책과 6축 로봇의 연결

[OpenPI DROID 예제](https://github.com/Physical-Intelligence/openpi/tree/main/examples/droid)와 [모델 설정](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L630-L642)에 맞춰 외부·손목 RGB 영상을 비율을 유지해 224×224로 맞춘다. 모델 입력에는 7축 Franka Panda의 관절각과 그리퍼 닫힘 비율이 필요하다. OpenPI가 프롬프트 처리와 정규화·역정규화를 수행한다.

1. 시작 시 UR5e TCP를 가상 Panda의 DROID 초기 자세와 정렬한다. 시뮬레이션에서는 플랜지를 기준점으로 쓴다. Panda의 +X는 UR5e 베이스의 −X에 대응한다(yaw 180°, [rig.py](ur5e/rig.py)의 `YAW_DEG`).
2. 매번 현재 TCP에서 가상 Panda의 역기구학을 풀고, RG2의 110 mm를 완전 열림으로 가정해 닫힘 비율을 계산한다. 역기구학 오차가 0.5 mm 또는 0.002 rad를 넘으면 중단한다.
3. 모델 출력은 15×8이다. [DROID 제어기](https://github.com/droid-dataset/droid/blob/main/droid/robot_ik/robot_ik_solver.py#L79-L90)에 맞춰 앞의 일곱 값에 0.2 rad를 곱해 가상 Panda 자세를 갱신한다. 1을 넘는 값은 OpenPI처럼 관절마다 자른다. 마지막 값이 0.5보다 크면 닫힘으로 해석한다.
4. Panda 순기구학으로 얻은 상대 변위를 UR5e의 TCP 목표로 변환한다. 가상 Panda는 DROID의 Franka가 같은 명령에 실제로 움직인 만큼 움직인다([Franka의 반응](#franka의-반응)). 목표는 MuJoCo 위치 제어기로 추종한다. 이 변환은 다른 로봇에서 학습한 정책을 살펴보기 위한 근사다. 화면에 보이는 도달 동작만으로 실제 충돌 회피나 작업 성공을 판단할 수 없다.

### UR5e 패키지 구성

| 파일 | 역할 |
| --- | --- |
| [rig.py](ur5e/rig.py) | 시뮬레이션의 카메라 위치, 손의 기준점, yaw. 서로 맞아야 하는 값이라 함께 바꾼다 |
| [kinematics.py](ur5e/kinematics.py), [ur5e_to_panda.py](ur5e/ur5e_to_panda.py), [panda_to_ur5e.py](ur5e/panda_to_ur5e.py) | 가상 Panda 기구학과 양방향 변환 |
| [policy.py](ur5e/policy.py) | 관측을 정책 입력으로, 정책 출력을 TCP 목표로 변환 |
| [scene.py](ur5e/scene.py), [simulation.py](ur5e/simulation.py) | 접촉이 있는 MuJoCo 모델과 제어 |
| [runner.py](ur5e/runner.py), [recording.py](ur5e/recording.py) | 관측·추론·실행 반복과 결과 저장 |
| [window.py](ur5e/window.py), [window_app.py](ur5e/window_app.py), [panel.py](ur5e/panel.py) | MuJoCo 창과 화면 구성 |
| [hardware.py](ur5e/hardware.py), [realsense.py](../ur5e/realsense.py) | 실기와 카메라 연결 |
| [real_session.py](ur5e/real_session.py), [real_window_app.py](ur5e/real_window_app.py) | 실기 구동 루프와 조작 창 |
| [dataset.py](ur5e/dataset.py) | 시연 데이터 변환 |
| [finetune](finetune/README.md), [models.py](models.py) | 파인튜닝, RETAIN 병합, 저장된 모델 찾기 |

팔 제어 계산과 RG2의 폭·각도 계산은 텔레옵 시뮬레이터와 공용인 [servo.py](../ur5e/servo.py), [rg2_visual.py](../ur5e/rg2_visual.py)에 있다.

## 양방향 변환 모듈

두 모듈은 [공통 기구학](ur5e/kinematics.py)과 에피소드 첫 TCP 자세, 베이스 간 회전각을 공유한다. TCP는 베이스 기준 위치(m)와 SciPy의 `Rotation` 쌍이다. 같은 에피소드에서는 변환기를 한 번씩만 생성한다.

| 모듈 | 입력 | 출력 |
| --- | --- | --- |
| [UR5eToPanda](ur5e/ur5e_to_panda.py) | `state(tcp, width_mm)` | Panda 관절각 7개와 그리퍼 닫힘 비율 1개 |
| [UR5eToPanda](ur5e/ur5e_to_panda.py) | `action(tcp, next_tcp, target_width_mm)` | 1/15초 동안의 정규화된 7축 관절 속도와 목표 닫힘 비율 |
| [PandaToUR5e](ur5e/panda_to_ur5e.py) | `pose(q)` | 절대 Panda 관절각 7개에 대응하는 UR5e TCP 자세 |
| [PandaToUR5e](ur5e/panda_to_ur5e.py) | `convert(q, actions, measured_tcp=tcp)` | 각 동작의 TCP 목표(`tcp`), 목표 폭(`width_mm`)과 닫힘 여부(`closed`) |

다음 예제는 UR5e의 2 mm 이동을 학습용 동작으로 바꾼 뒤 실행용 목표로 복원한다. 정책 추론 시에는 `action[None]` 자리에 모델이 반환한 `(N, 8)` 배열을 넣는다.

```python
import numpy as np
from scipy.spatial.transform import Rotation
from vai_robotics.pi05_droid.ur5e import PandaToUR5e, UR5eToPanda

start = np.array([-.13, .49, .48]), Rotation.from_euler("x", np.pi)
next_tcp = start[0] + [0., .002, 0.], start[1]
encoder = UR5eToPanda(start, yaw_deg=180)
decoder = PandaToUR5e(start, yaw_deg=180)

state = encoder.state(start, width_mm=75.)
action = encoder.action(start, next_tcp, target_width_mm=0.)
targets = decoder.convert(state[:7], action[None], measured_tcp=start)
print(targets.tcp[0], targets.width_mm[0], targets.closed[0])
```

가상 Panda의 같은 손끝 자세에 여러 관절 조합이 대응한다. 매번 같은 초기값과 관절 범위로 역기구학을 풀어 학습과 추론의 기준을 맞춘다. 왕복 변환은 TCP 위치와 방향으로 평가한다. 원래 Panda 관절각이나 속도 제한을 넘어선 움직임까지 복원되지는 않는다.

## UR5e 시연을 파인튜닝 데이터로 변환

[UR5e 시연 기록](../ur5e/README.md#시연-데이터셋-기록)으로 만든 **LeRobot v3.0** 디렉터리를 지정한다. `meta/info.json`이 있는 경로여야 한다. RG2의 관측 폭과 명령 폭, 전면·손목 영상, 에피소드별 작업 지시가 필요하다. 두 카메라의 이름이 다르면 `--front`, `--wrist`로 지정한다. 녹화할 때의 손목 카메라도 [방향 기준](#방향-기준-yaw-180)에 맞아야 한다. 변환에는 모델 가중치나 실기 연결이 필요하지 않다.

```bash
uv run --locked --project vai_robotics/pi05_droid -m vai_robotics.pi05_droid.ur5e convert \
  --source datasets/ur5e/real/eef-delta-position \
  --output datasets/pi05_droid/my_task \
  --front front --wrist wrist
```

- 출력은 현재 OpenPI 환경이 읽는 **LeRobot v2.1**이다. 원본 디렉터리 밖에 새 경로를 지정한다. 변환할 수 없는 에피소드가 있으면 모두 표시하고 아무것도 저장하지 않는다. `--skip-episodes`로 빼고 다시 실행한다. 사용한 yaw, 손끝 거리, Franka의 반응, 카메라 이름과 에피소드별 스텝 수는 `meta/vai_dataset.json`에 함께 저장된다.
- 매 에피소드의 첫 자세에서 정렬을 새로 시작한다. `control.elapsed_s`를 기준으로 50 Hz 기록을 15 Hz로 맞춘다. 실측 `observation.eef_pose`의 xyz는 선형 보간하고 wxyz 쿼터니언은 구면 선형 보간한다. 제어 주기가 0.12초보다 길게 끊긴 구간은 변환을 중단한다.
- TCP 모드와 관절 모드 모두 연속된 **실측 자세**로 팔 동작을 추정한다. 가상 Panda가 그 자세를 따라가게 하는 명령을 [Franka의 반응](#franka의-반응)에서 거꾸로 구한다. 1을 넘는 명령은 자르고 그 스텝 수를 표시한다. 한 스텝에 0.2 rad 넘게 움직이면 오류를 낸다. 앞뒤의 멈춘 구간과, 다음 관측이 없는 마지막 시점은 제외한다.
- `--fingertip-offset-mm`은 TCP에서 손끝까지의 거리다. 생략하면 [experiment.toml](experiment.toml)의 값을 쓴다. 시뮬레이션에서 녹화한 시연에는 0을 준다.
- `gripper_position`은 보간한 실측 폭을, `actions[:, 7]`은 해당 시각까지의 마지막 명령 폭을 닫힘 비율로 변환한다. 영상도 해당 시각까지의 마지막 프레임을 사용한다. [OpenPI 입력 변환](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L427-L463)이 외부 카메라 필드 두 개를 요구하므로 전면 영상을 두 필드에 저장한다. 모델은 첫 전면 영상과 손목 영상을 사용한다.
- 학습과 병합은 [파인튜닝 안내](finetune/README.md)를 따른다. 기존 DROID 정규화 통계를 사용한다.

영상 없이 수치만 변환할 때는 [convert_recording](ur5e/ur5e_to_panda.py)에 한 에피소드의 배열 네 개를 전달한다. 결과의 `source_indices`로 해당 관측 시점의 원본 프레임을 찾을 수 있다.

```python
from vai_robotics.pi05_droid.ur5e import convert_recording

batch = convert_recording(
    rows["control.elapsed_s"], rows["observation.eef_pose"],
    rows["observation.state"], rows["action"], yaw_deg=180,
)
print(batch.joint_position.shape, batch.gripper_position.shape, batch.actions.shape)
```

## 선택 사항 · 실기 상태 읽기

`sim`은 실기와 카메라를 열지 않는다. `check`와 `shadow`는 실기 주소를 모두 지정해야 한다. `--extra hardware`로 드라이버를 추가하고 [UR 컨트롤러의 RTDE 서비스](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html)를 확인한다. 현재 컨트롤러 주소와 RG2 Compute Box 주소를 각각 셸 변수 `ROBOT_IP`, `GRIPPER_IP`에 지정한 후 실행한다.

```bash
uv run --locked --project vai_robotics/pi05_droid --extra hardware -m vai_robotics.pi05_droid.ur5e check --robot-ip "$ROBOT_IP" --gripper-ip "$GRIPPER_IP"
uv run --locked --project vai_robotics/pi05_droid --extra hardware -m vai_robotics.pi05_droid.ur5e shadow --robot-ip "$ROBOT_IP" --gripper-ip "$GRIPPER_IP" \
  --prompt "Move the gripper above the red block." --output "logs/ur5e/shadow-$(date +%Y%m%d-%H%M%S)"
```

- `check`는 모델을 불러오지 않고 관절각, TCP, RG2 폭과 두 영상의 크기를 표시한다.
- `shadow`는 매 추론마다 실측 관절각과 폭에서 시뮬레이션을 다시 시작한다. 실측 TCP와 시뮬레이션 플랜지의 상대 변환을 유지해 예측 동작을 재생한다. 실물 팔이나 그리퍼에 명령을 전송하지 않고 실물 영상을 파일에 저장하지 않는다.
- USB 기본 배치는 전면 D435i와 손목 D405다. 필요하면 `--front-serial`과 `--wrist-serial`로 지정한다. 기존 ZMQ 영상 송출기를 쓰면 `--front tcp://127.0.0.1:5570 --wrist tcp://127.0.0.1:5571`로 두 채널을 지정한다. 피드백이나 영상이 누락되면 실행을 중단한다.

### 방향 기준 (yaw 180°)

정책은 Panda를 기준으로 움직임을 내므로, Panda의 앞쪽(+X)이 UR5e의 어느 방향인지 정해야 한다. 이 패키지는 `sim`, `shadow`, `real`, `convert`에서 항상 180°, 즉 UR5e 베이스의 −X로 계산한다. 이 값은 정책에 넣는 관절 상태와 정책이 낸 움직임을 UR5e로 옮길 때 모두 쓰인다. 영상은 바꾸지 않는다.

그래서 시작 자세의 손목 영상이 DROID와 같아야 한다.

- 그리퍼가 영상 아래쪽 가운데에 있고 두 손가락이 좌우로 보인다.
- 영상 위쪽이 UR5e 베이스의 +X를 향한다. 팔을 +X로 조금 옮기면 물체가 화면 아래로 내려간다.

카메라 장착이나 시작 자세의 J6이 바뀌어 이 조건이 깨지면, 팔이 정책이 의도한 곳과 다른 방향으로 간다. 몇 도의 차이는 괜찮지만(3°면 25 cm에 약 1.3 cm) 더 크면 카메라를 다시 단다. 텔레옵 패널의 **앞뒤·좌우 반전 (180°)** 은 조작자가 보는 방향에 손동작을 맞추는 설정이며 이 값과 관계없다.

## Franka의 반응

정책이 내는 관절 속도는 1/15초 동안의 이동 목표다. DROID의 Franka는 부드럽게 제어되어 그 시간에 목표까지 가지 못하고, 다음 목표는 [실제로 도달한 위치에서 다시 잡는다](https://github.com/droid-dataset/droid/blob/main/droid/franka/robot.py). 목표를 모두 더해 그대로 따라가면 실제 Franka보다 3배쯤 멀리, 빠르게 움직인다.

그래서 가상 Panda는 한 스텝에 `0.0855 × 목표까지의 변화량 + 0.698 × 직전 스텝의 이동량`만큼 움직인다([`FRANKA_RESPONSE`](ur5e/kinematics.py)). 추론하는 동안 팔이 기다려도 직전 이동량은 다음 추론으로 이어진다. 이 값은 [DROID 공개 데이터](https://huggingface.co/datasets/cadene/droid_1.0.1)의 에피소드 0, 900, 1800, …, 90000(101개)에서 8스텝 동안의 관절 오차가 가장 작도록 구했다. 우리 과제의 결과로 조절하지 않는다.

구할 때 쓰지 않은 에피소드 106개에서 8스텝 뒤의 손 위치 오차(중앙값)와 이동 거리다. 사람이 원격 조종한 데이터이므로 정책을 실행할 때의 Franka와 똑같다고 확인한 것은 아니다.

| 방식 | 오차 | 실제 Franka 대비 이동 거리 |
| --- | --- | --- |
| 목표를 모두 더함 | 129 mm | 321% |
| 지금 방식 | 20 mm | 91% |

`DroidPolicy`를 쓰는 모든 실행(`sim`, `shadow`, `real` 등)에 적용된다. `convert`는 이 반응을 거꾸로 계산해 학습할 명령을 만든다. 그래서 파인튜닝한 모델과 병합한 모델도 공개 모델과 똑같이 실행한다. 이 값을 바꾸면 데이터를 다시 변환해야 한다. 관절 위치를 내는 모델은 아래처럼 다르다.

## 관절 위치 모델 (`pi05_droid_jointpos`)

`pi05_droid_jointpos`는 속도 대신 관절의 목표 각도를 내는 별도의 공개 모델이다. `download pi05_droid_jointpos`로 받고(12.44 GB) `--model pi05_droid_jointpos`로 실행한다. 속도 모델과 가중치를 섞을 수 없다. 이 저장소의 `finetune train`과 `finetune evaluate`는 속도 모델만 다루고, `finetune merge`는 둘 다 다룬다.

모델 기록(`assets/model.json`)의 `control`이 [변환 방식](ur5e/kinematics.py)을 정한다. 학습 데이터를 만든 방법과 같아야 하는 값이며 실험 설정이 아니다. 기록에 없으면 속도 모델이다.

| 값 | 속도 모델 | 관절 위치 모델 |
| --- | --- | --- |
| `positions` | 속도를 `0.2 rad`씩 더함 | 목표 각도를 그대로 사용 |
| `response` | Franka의 반응 | 공개 모델은 Franka의 반응, 시연으로 학습한 모델은 `[1, 0]`(목표까지 이동). 시연의 정답이 명령이 아니라 실제로 도달한 다음 자세이기 때문이다 |
| `reach_m` | 0.2104 (Panda 손) | 0.27517 (DROID의 Robotiq) |
| `lift_m` | 0 | 0.07. 가상 Panda만 높여 관절 한계를 피한다. 로봇은 올라가지 않는다 |
| `continuous` | 시작 자세에 가까운 해 | 직전 해에 가까운 해. 관측 사이의 경로도 따라간다 |

한 스텝에 관절이 0.2 rad 넘게 움직이는 목표는 DROID의 한계와 같게 자르고 창의 `Speed`에 센다.

## 실기 구동

`real`은 실제 UR5e를 움직인다. 모의 로봇으로만 시험했으므로 첫 실행에서는 비상정지 버튼에 손을 두고 물체 없이 시작한다. 창의 STOP은 소프트웨어 정지이며 비상정지를 대신하지 않는다. 현재 작업대의 주소와 측정값은 [실기 설정 기록](REAL_ROBOT.md)에 있다. 정책은 테이블, 지그, 사람을 피하지 않는다.

1. 펜던트에서 active TCP, 페이로드, 안전 평면이 맞는지 확인한다. 높이와 범위 제한은 이 TCP를 기준으로 하므로 TCP를 바꾸면 다음 단계의 높이를 다시 잰다. 원격 제어를 켜고 실행 중인 프로그램을 정지한다. 다른 텔레옵 세션도 닫는다.
2. 그리퍼를 완전히 닫은 상태로 손끝을 테이블에 가볍게 대고 펜던트의 TCP Z(베이스 기준)를 읽는다. RG2는 닫힐수록 손끝이 내려가므로 닫은 상태에서 잰다. 이 값을 [experiment.toml](experiment.toml)의 `min_z_closed_mm`에 넣는다. 그리퍼를 벌렸을 때의 최저 높이는 여기서 계산한다. 여유를 더하면 테이블에 덜 닿지만 낮은 물체를 집지 못한다.
3. 손가락이 아래를 향하고 작업 공간이 두 카메라에 보이는 시작 자세로 팔을 옮긴 뒤 실행한다.

```bash
uv run --locked --project vai_robotics/pi05_droid --extra hardware -m vai_robotics.pi05_droid.ur5e real --robot-ip "$ROBOT_IP" --gripper-ip "$GRIPPER_IP" \
  --prompt "Move the gripper above the red block."
```

결과에 영향을 주는 값은 모두 [experiment.toml](experiment.toml)에 설명과 함께 있다. `real`, `shadow`, `check`가 이 파일을 읽으며 같은 값을 명령 옵션으로 줄 수는 없다. 난수 시드만 `--seed`로 준다. 사용한 값은 켤 때 터미널에 표시되고 실행마다 `run.json`에 남는다.

창 위쪽에는 두 카메라의 실시간 영상, 아래에는 실측 관절각으로 그린 로봇, 오른쪽에는 마지막 추론에 들어간 영상과 상태가 나온다.

- **START**는 입력한 태스크를 시작한다. 마우스로만 누를 수 있고 Enter로는 움직이지 않는다. `predictions`번 추론한 뒤 스스로 멈춘다.
- **STOP** 또는 Esc는 팔을 멈추고 제어 연결을 끊는다. 창이 포커스를 잃어도 멈춘다.
- **RESET**은 관절별 최대 20°/s로 시작 자세에 돌아간다. 시작 자세는 `initial_joints_deg`다. 터미널에 그 위치가 표시된다.
- **GRIP RESET**은 안전 스위치가 눌려 잠긴 그리퍼의 전원을 껐다 켠다. 눌린 것을 먼저 푼다. 팔이 멈춰 있을 때만 되고, 끝날 때까지 약 6초 동안 START와 RESET은 듣지 않는다.
- **VIDEO**는 마지막 실행의 영상을 데스크톱 기본 재생기로 연다. 한 번이라도 실행한 뒤에 나타난다.

`--phone`을 붙이면 휴대폰에서도 영상과 상태를 보고 START, STOP, RESET, GRIP RESET을 쓸 수 있다. 창의 QR 코드로 연다.

- 조작은 QR 코드를 찍은 휴대폰만 된다. 코드의 열쇠는 켤 때마다 바뀐다. 주소만 입력하면 보기 전용이고, 로봇과 같은 네트워크에 있으면 누구나 볼 수 있다.
- STOP은 바로 작동하고 나머지는 0.7초 눌러야 한다.
- 휴대폰에서 시작한 동작은 그 휴대폰이 2초 동안 응답하지 않으면 멈춘다. 화면이 꺼져도 멈추므로 휴대폰의 자동 잠금 시간을 실행보다 길게 둔다.
- 휴대폰의 STOP은 Wi-Fi에 달려 있으니 비상정지 버튼을 대신하지 못한다.
- 열리지 않으면 PC 방화벽에서 8090 포트(`--phone-port`)를 허용한다.

로봇 그림 위의 `FILTERED`는 이번 실행에서 정책이 낸 대로 실행되지 않은 액션(15 Hz 한 스텝)의 수다. 다음 START까지 남아 있다.

| 항목 | 센 것 |
| --- | --- |
| `Height` | TCP 목표가 최저 높이보다 낮아서 올린 액션 |
| `Wall` | TCP 목표가 `min_x_mm`을 넘어서 당긴 액션 |
| `Reach` | `reach_mm`을 벗어나서 당긴 액션. `reach_mm`이 `inf`면 나오지 않는다 |
| `Speed` | 관절 속도가 [-1, 1]을 벗어나서 자른 액션 (OpenPI와 같음). 관절 위치 모델은 목표가 0.2 rad보다 먼 액션 |

`max`는 가장 크게 바꾼 양이고, 지금 걸려 있는 항목은 주황색으로 `now`에 그 양이 나온다. 위치는 1 mm 넘게 바뀐 것만 센다. 목표는 매 추론에서 실제 위치를 기준으로 다시 정해지므로, `max`는 정책이 끝까지 가려던 거리가 아니라 한 번의 추론에서 더 가려던 거리다.

실행마다 `logs/ur5e/real-<날짜>-<시각>/`에 기록이 남는다. 위치는 `--record-dir`로 바꾼다. 카메라 영상이 들어 있으며 Git에는 올라가지 않는다.

| 파일 | 내용 |
| --- | --- |
| `video.mp4` | 전면과 손목 영상, 시각, 추론 번호, TCP, 그리퍼 폭 |
| `run.json` | 과제 문장, 설정, 실행 시간, 끝난 이유, 제한에 걸린 액션 수(`filtered`) |
| `trajectory.jsonl`, `observations/` | 추론마다 정책의 출력과 목표, 정책에 들어간 영상 |
| `states.jsonl` | 측정한 관절과 TCP, 그때까지 제한에 걸린 액션 수 |

정책은 손끝을 중심으로 손을 움직이고 기울인다. 로봇의 active TCP가 손끝보다 위에 있으면 `fingertip_offset_mm`에 TCP에서 손끝까지의 거리를 준다(`shadow`, `real`, `convert`). 펜던트의 TCP는 바꾸지 않는다. `min_z_closed_mm`과 표시되는 위치는 계속 active TCP 기준이다. `sim`에는 적용되지 않는다.

손목 영상이 하얗게 날아가면 `wrist_exposure_ms`로 USB D405의 노출을 고정한다. 프로그램을 끝내면 자동 노출로 돌아간다.

TCP 목표는 손끝이 테이블에 닿는 높이 이상으로 자른다. 이 높이는 그리퍼를 닫고 똑바로 세웠을 때 `min_z_closed_mm`이고, 벌리거나 기울여서 손끝이 올라가면 그만큼 낮아지지만 `min_z_mm`보다 낮아지지는 않는다. `min_z_mm`은 그리퍼 몸체가 물체를 눌러 안전 스위치가 잠기는 것을 막는다. 그리퍼가 들어갈 자리보다 큰 물체는 이 높이에서도 눌릴 수 있다. 낮은 곳에서 그리퍼를 닫으면 내려오는 손끝에 맞춰 팔이 올라간다. TCP와 손목 플랜지의 X는 `min_x_mm` 이상으로 자른다. 로봇 앞의 벽을 막는 값이다. `reach_mm`이 `inf`가 아니면 리셋 자세에서 축마다 그 거리 이내로도 자른다. 이 제한들은 OpenPI에 없고 정책의 동작을 바꾸므로, 실험에 썼다면 값을 함께 보고한다. 자르는 기준은 TCP이므로 팔꿈치나 그리퍼 몸체의 충돌은 막지 못한다. OpenPI의 DROID 실행 코드처럼 15 Hz로 실행하며, 텔레옵의 속도 제한이나 별도의 속도 설정은 없다. 빠르기는 [Franka의 반응](#franka의-반응)을 따른다. 팔이 목표보다 `stop_lag_mm` 또는 `stop_lag_rad` 넘게 뒤처지면 멈춘다. 8스텝이 끝나면 OpenPI처럼 팔이 자리 잡기를 기다리지 않고 바로 새 영상과 상태를 읽는다. 추론하는 동안에는 마지막 목표에서 기다린다. 카메라, 로봇 피드백, 추론, 창 가운데 하나라도 응답이 끊기거나 UR이 보호 정지하면 멈추고 이유를 표시한다. RG2의 안전 스위치가 눌리면 그리퍼가 잠기므로 실행을 멈추고 창에 `GRIPPER LOCKED`를 표시한다. 잠긴 동안에는 START를 할 수 없고, RESET으로 팔을 뗀 뒤 그리퍼 전원을 껐다 켜야 풀린다. USB 카메라가 끊긴 경우에는 멈춘 상태에서 2초 뒤부터 자동으로 다시 연결하므로, 영상이 돌아오면 RESET부터 다시 시작한다. 끊긴 실행은 이어서 하지 않는다.

그리퍼는 `use_gripper = true`일 때만 움직인다. 그러면 정책이 RG2를 여닫고 RESET은 팔을 옮기기 전에 그리퍼를 연다. 파지력은 `gripper_force_n`으로 정한다.

## 실기 없는 테스트

```bash
MUJOCO_GL=osmesa uv run --locked --project vai_robotics/pi05_droid \
  -m unittest discover -b -s vai_robotics/pi05_droid -t .
```

`local` 그룹에는 [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479), 학습 설정에서 사용하는 LeRobot과 GPU 의존성이 포함된다. 데이터셋 내보내기와 해당 테스트는 이 그룹이 필요하다. 클라이언트만 설치할 때는 `uv sync`와 `uv run`에 `--no-group local`을 붙인다. 시뮬레이션에서 모델을 호출하려면 로컬 서버의 포트를 지정한다.
