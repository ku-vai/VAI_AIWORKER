# VAI_AIWORKER

- [환경 설치](SETUP.md): Python 3.12 / LeRobot 0.6.1, `ri_motion_v5_py312` 커널
- [VR·Joint·EEF·Base 실행](VR_teleoperation/README.md): 공통 JSON 제어 코드와 노트북 위치
- [로봇 worker 업데이트](VR_teleoperation/docs/WORKER_SETUP.md): Base JSON 지원에 필요한 파일과 실행 명령
- [macOS 환경 복원](environments/README.md)

## Agentic · FFW-SG2 로봇 실험

[Agentic 설치 및 실기 연결 안내](vai_robotics/agentic/README.md) · [대시보드 개발](vai_robotics/agentic/dashboard/README.md)

저장소 루트에서 Python 3.12 환경과 Node.js 22.12 이상을 사용한다. 처음 설치할 때 아래 명령으로 대시보드를 빌드한다.

```bash
conda activate ri_motion_v5_py312
python -m pip install -r vai_robotics/agentic/requirements.txt
npm --prefix vai_robotics/agentic/dashboard ci
npm --prefix vai_robotics/agentic/dashboard run build
python -m vai_robotics.agentic
```

이후에는 `python -m vai_robotics.agentic`으로 시작한다. [실험실](http://127.0.0.1:8767/)에서는 MuJoCo의 티셔츠 장면을 보며 한 모델에 지시하고, [비교 실험](http://127.0.0.1:8767/#batch)에서는 Direct·Agentic·Apple AMP1을 같은 초기 상태에서 실행한다. 실행 기록에 모델 입출력, 전체 영상과 동작만 담은 영상을 보관한다.

## UR5e MuJoCo 시뮬레이터

[환경 설치](SETUP.md)에서 만든 환경을 활성화하고 저장소 루트에서 실행한다.

```bash
python -m vai_robotics.ur5e.sim
```

UR5e가 홈 자세로 열리면 오른쪽 **Control** 패널의 슬라이더로 여섯 관절을 움직일 수 있다.
[UR5e 시뮬레이터 노트북](vai_robotics/ur5e/notebooks/sim_teleop.ipynb)에서도 같은 뷰어를 실행할 수 있다.
창 없이 모델과 관절 동작만 확인하려면 `python -m vai_robotics.ur5e.sim --check`를 실행한다.

Quest 3 또는 3Dconnexion SpaceMouse로 TCP를 조작하려면 [UR5e teleop 실행 안내](vai_robotics/ur5e/README.md)를 따른다. [시뮬레이션 노트북](vai_robotics/ur5e/notebooks/sim_teleop.ipynb)과 [실기 노트북](vai_robotics/ur5e/notebooks/real_teleop.ipynb)에서 같은 입력 방식을 선택할 수 있다.

[π0.5 DROID 실행 안내](vai_robotics/pi05_droid/README.md)와 [추론 노트북](vai_robotics/pi05_droid/ur5e/sim_pi05_droid.ipynb)에서 전면·손목 영상과 지시문으로 UR5e의 MuJoCo 동작을 확인할 수 있다.
기록한 UR5e 시연은 [양방향 변환 모듈과 파인튜닝 데이터 변환 안내](vai_robotics/pi05_droid/README.md#양방향-변환-모듈)에 따라 가상 Panda의 관절 상태와 DROID 동작으로 변환할 수 있다. 녹화부터 [파인튜닝, RETAIN 병합, 실행까지의 안내](vai_robotics/pi05_droid/finetune/README.md)도 있다.

## 배포 파일 관리

- `VR_teleoperation/`의 실행 코드·모델·Quest 클라이언트와 기존 Joint·EEF·Base 노트북 진입점을 유지한다. 작업자 보정 프로필 JSON·원본 궤적 JSON·보정 수집 로그 JSONL은 모두 Git에 포함하며, 그 외 실행 로그·캐시·생성 바이너리는 제외한다.
- `ros2_ws/build/`, `ros2_ws/install/`, `ros2_ws/log/`, 기존 BVH 데이터와 Leap Motion 압축파일은 로컬 파일을 보존하고 Git 추적에서 제외했다. 이미 배포한 로봇의 설치 디렉터리를 삭제하라는 뜻은 아니다.
- ROS 소스의 11개 gitlink는 유지한다. 현재 루트 `.gitmodules`에 해당 URL이 등록되어 있지 않으므로, 새 로봇 환경을 재빌드하려면 소스 저장소 URL·버전과 빌드 절차를 먼저 복원해야 한다. Git에서 제외한 설치 산출물만으로 소스 복원 가능성을 가정하지 않는다.
- `VR_teleoperation/tests/`, 검증 스크립트, 기존 v1 원본 궤적은 재현·회귀 검사를 위해 소스 저장소에 유지한다. 과거 SIM 확인 기록은 로컬 보관하며 현재 실행에는 필요하지 않다.
