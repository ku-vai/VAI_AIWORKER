# RoboLab-120

[RoboLab](https://github.com/NVlabs/RoboLab)은 로봇 조작 과제를 시뮬레이션하고 성공 여부를 평가하는 벤치마크다. 대시보드에서 과제와 시드를 정한 뒤 직접 설정, [NVIDIA Astranomy](../../research/astranomy/README.md), [Apple AMP1](../../research/amp1/README.md) 중 원하는 정책을 선택한다.

## 대시보드에서 한 과제 실행하기

1. [Agentic](../../README.md)을 실행하고 **새 세션 → 실행 환경 → RoboLab · Isaac Sim**을 연다. `banana`, `mug`, `stacking` 등으로 과제명과 영문 지시문을 검색하거나 속성 태그를 선택한다.
2. 기본·간략·상세 중 제공되는 지시문을 선택하고 시드를 입력한다. 세션을 시작한 뒤 지시문을 직접 수정할 수도 있다. 모델은 실행 직전 입력창의 문장을 받는다. 시뮬레이터의 성공 조건은 원래 과제로 고정된다.
3. **단일 실행**에서 모델과 정책을 고르고 **실험 실행**을 누른다. Isaac Sim과 DROID 단일 팔을 새로 초기화한다. 첫 화면까지 수십 초가 걸릴 수 있다. 세션 생성과 과제 탐색만으로는 모델을 호출하지 않는다.
4. **세션 대화**와 **실행 기록**에서 영상, 요청과 응답, 도구의 코드와 반환값, 실행 동작을 확인한다. **RoboLab 판정**은 과제 코드가 성공 조건을 확인한 결과다. 성공은 조건 충족, 실패는 미충족, 판정 없음은 평가가 끝나지 않은 경우다. 모델 자기 평가와 수동 평가는 따로 기록한다.
5. 여러 과제를 비교하려면 **비교 실험 → 과제 추가**에서 더 선택한다. 각 과제의 지시와 시드를 유지한 채 정책과 모델의 조합을 순서대로 실행한다.

### 실행 환경

GPU, Isaac Sim, Isaac Lab, DROID 자산과 장면이 준비된 RoboLab 컨테이너를 실행해 둔다. 서버는 기본적으로 `docker exec -i -w /home/robolab/RoboLab robolab .venv/bin/python -u`를 사용한다. 컨테이너와 내부 저장소 경로는 서버의 `AGENTIC_ROBOLAB_CONTAINER`, `AGENTIC_ROBOLAB_ROOT`로 지정한다. Docker를 사용할 수 없는 환경에서도 SG2 실험과 기존 기록 열람은 가능하다.

[과제 검색](catalog.py)은 설치된 소스의 정적 지시문과 속성을 읽어 RoboLab-120 목록과 대조한다. **직접 설정**은 [Isaac 워커](isaac_worker.py)로 이 설치본의 상대 IK와 평가기를 실행한다. 확인한 버전은 `0aef241fb088ca21bb4ebd24448940ed56620d17`이다. 연구 프리셋은 아래 고정한 버전을 사용한다. 각 실행의 `task_revision`에 실제 사용한 버전을 기록한다.

### 연구 프리셋 설치

Linux 호스트에 Git LFS, uv와 bubblewrap(`bwrap`)을 준비한다. 위 컨테이너는 호스트 네트워크와 쓰기 가능한 `/workspace` 바인드 마운트가 필요하다. 호스트와 컨테이너의 작업 사용자가 동일한 UID로 이 경로를 읽고 쓸 수 있어야 한다. 검증한 환경은 컨테이너의 Python 3.11, Isaac Sim 5.0, Isaac Lab 2.2다.

저장소 루트에서 실행한다. 첫 명령은 연구 코드, 가상환경과 용량이 큰 RoboLab 에셋 두 버전을 받는다. 실험 도중에는 설치를 변경하지 않는다. 두 번째 명령은 다운로드, 모델 호출, 시뮬레이터 구동 없이 소스 버전, 공유 경로, 샌드박스와 임포트를 확인한다.

```bash
python -m vai_robotics.agentic.research.setup
python -m vai_robotics.agentic.research.setup --check
```

- [설치 모듈](../../research/setup.py)은 `.cache/agentic/research`에 지정 커밋을 받는다. 다른 경로를 쓰면 설치와 서버 모두 `AGENTIC_RESEARCH_ROOT`를 지정한다. 기존 RoboLab 설치와 컨테이너의 가상환경은 유지한다.
- `/workspace/.agentic-amp` 아래에는 버전별로 필요한 파일과 Python 3.11용 패키지를 둔다. 같은 파일시스템에서는 하드 링크를 사용한다. AMP 샌드박스 자체 검사가 실패하면 실행을 차단한다.
- **Direct와 Agentic**은 `364f1b8`의 DROID 실행기, **AMP1**은 `ml-amp d887c5f`와 RoboLab `9db0aaf`를 사용한다. 카메라를 활성화한 뒤 정책을 선택한다. 실험마다 초기화·평가 기록을 확인한다.
- 직접 설정과 연구 정책의 한도는 [한도와 동작 형식](../../README.md#한도와-동작-형식)에 정리돼 있다.

### 직접 설정의 모델 입출력

- 기본 관측은 외부 좌측·외부 우측·손목 RGB 이미지 3장, 팔 관절각 7개와 그리퍼 닫힘 비율이다. 관절 정보는 끌 수 있다. 시뮬레이터의 물체 정답 좌표와 성공 판정은 모델 입력에서 제외한다.
- [모델 정책](policy.py)은 한 번에 1~15개의 `[dx, dy, dz, rx, ry, rz, grip]`을 받는다. 이동은 m, 회전 벡터는 rad이고, 변위 크기는 0.1 m 이하, 회전은 0.5 rad 이하다. DROID의 상대 IK가 두 벡터에 0.5 배율을 적용한다. 그리퍼는 0~1 중 0.5를 초과하면 닫는다. 과제별로 정해 둔 동작은 없다.
- [실행기](client.py)는 한 묶음을 검증한 뒤 15 Hz로 한 스텝씩 실행하고 새 관측을 요청한다. 한도는 모델 40회, 제어 600스텝과 환경 한도 중 먼저 도달하는 값이다. 전체 영상은 모델 응답 대기 시간을 포함하며 동작 영상에서는 대기 구간을 뺀다.

### CLI

첫 번째 명령은 웹 서버를 연다. 나머지는 실제 모델을 호출하고 종료한다. `--run-task`는 과제의 지시문을, `--instruction`은 사용자가 작성한 지시문을 선택한다.

```bash
python -m vai_robotics.agentic --task BlocksInBinTask --seed 7
python -m vai_robotics.agentic --task BananaInBowlTask --variant specific --run-task --persistent
python -m vai_robotics.agentic --task ReorientRedMugTask --inputs image --instruction '빨간 머그컵을 세워 줘.'
python -m vai_robotics.agentic --task BananaInBowlTask --preset agentic --agentic-turns 240 --run-task
python -m vai_robotics.agentic --task BananaInBowlTask --task FruitsOnPlate3Task \
  --preset direct --preset agentic --preset amp1 --seed 0 --run-task
```

## 원 연구의 과제 선택

[과제 목록](tasks.json)은 [Astranomy 원문](https://research.nvidia.com/labs/srl/projects/astranomy/) 표 1의 30개 과제와 나머지 90개를 담고 있다. [SUITES](./__init__.py)가 이를 `ablation30`, `full120`으로 제공한다. 두 연구가 사용하는 RoboLab 버전에서 120개 과제의 클래스 이름이 일치한다.

|선택|NVIDIA 기본 횟수|Apple 기본 횟수|
|---|---:|---:|
|개별 과제 한 개, 예를 들어 `BananaInBowlTask`|5회|10회|
|`ablation30`|150회|300회|
|`full120`|600회|1,200회|

횟수는 조건 하나를 기준으로 한다. Apple의 Basic과 Assistive 비교는 두 배, 센서 입력 4조건 비교는 네 배다. Apple에서 `ablation30`을 고르면 NVIDIA가 비교용으로 선정한 과제에 AMP1을 적용한다.

Astranomy 표 2의 1~15개 동작 묶음을 사용한 초기 30개 과제와 이력 비교용 23개 과제의 개별 목록은 확인되지 않았다. 이들을 `ablation30`에 임의로 대응시키지 않았다. `direct`는 선택한 모든 과제에서 한 번에 3~15개 목표를 생성한다. 초기 조건은 `direct-legacy`에서 선택한다.

## 같은 과제로 실행 스크립트 만들기

**연구 라이브러리 → 원본 벤치마크**에서 연구별로 같은 과제를 선택하고 **스크립트 저장**을 누른다. 또는 저장소 루트에서 아래처럼 한 번씩 실행할 스크립트를 만든다. 스크립트를 생성하는 동안 모델을 호출하지 않는다.

```bash
python -m vai_robotics.agentic.research.astranomy.native \
  --preset direct --task BananaInBowlTask --seeds 0 > nvidia-one.sh
python -m vai_robotics.agentic.research.amp1.native \
  --preset amp1-basic --task BananaInBowlTask --runs 1 > apple-one.sh
```

|연구|실행 위치와 조건|
|---|---|
|[NVIDIA 공개 구현](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native)|RoboLab 커밋 `364f1b88`의 저장소 루트에서 실행한다. 기본적으로 과제마다 시드 0~4로 별도 프로세스 5개를 순서대로 실행한다.|
|[Apple 재현 환경](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/reproducibility.md)|`ml-amp` 루트에서 실행한다. 전용 `external/robolab`은 v0.3.1 커밋 `9db0aaf0`을 쓴다. 환경 생성 시 시드를 0으로 설정하고 기본적으로 과제마다 10회 평가한다.|

각 연구의 설치 및 모델 인증을 마친 뒤 해당 저장소에서 `bash 파일경로`로 실행하면 모델 사용료가 발생할 수 있다. 두 연구의 버전과 초기화 절차가 다르므로 같은 과제명과 시드를 사용해도 출발 상태가 같다고 가정할 수 없다. 결과와 함께 코드 버전, 모델, 과제별 반복 횟수와 시드 방식을 기록한다.

원본 벤치마크 스크립트의 결과는 각각의 외부 저장소에 저장된다. 대시보드에서 실행한 개별 시도와 비교 실험은 기본적으로 `logs/ai_worker`에 저장한다.
