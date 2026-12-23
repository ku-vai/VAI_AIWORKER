# NVIDIA Astranomy

[NVIDIA의 Astranomy 연구](https://research.nvidia.com/labs/srl/projects/astranomy/)에서 공개한 [RoboLab 정책 코드](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native)를 DROID에서 사용한다. FFW-SG2 티셔츠 환경은 양팔 동작과 입력 규약을 바꾼 변형이다.

## RoboLab에서 정책 실행하기

[연구 환경 설치](../../benchmarks/robolab/README.md#연구-프리셋-설치) 후 **새 세션 → RoboLab**에서 과제를 고르고 단일 실행에서 원하는 정책과 모델을 선택한다. [실행기](runner.py)는 커밋 `364f1b8`의 관측 구성, 동작 검증, 제어와 평가 코드를 사용한다. 과제별 동작을 미리 정하지 않는다.

- **Direct**는 지정된 관측 시점과 관절값을 읽고 `emit_eef_actions` 등의 동작 도구를 호출한다. 각 호출이 독립적이다.
- **Agentic**은 목표 하나를 정해 최대 5스텝 제어한다. 전체 이력과 Codex를 선택하면 에피소드의 App Server 스레드를 이어 간다. 이력 제한 조건은 공개 실행기의 이력 선택기를 사용한다. Chat Completions는 같은 관측 블록과 도구를 명시적 대화로 전달하는 별도 조건이다.
- 대시보드의 Agentic 기본값은 240회다. `--agentic-turns` 또는 **Agentic 호출 한도**로 1~1,000회까지 정할 수 있다. [공개 실행기](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native/agentic/run_config.py#L73)의 기본값은 150회다. 대시보드는 거절 후 재시도도 한도에 포함한다. 과제 스텝과 성공 판정은 환경을 따른다.
- `astranomy`와 `task_revision`에서 적용한 조건을 확인한다. 모델 선택, 한도, 실행 횟수, 입력 문장 등 논문과 달라진 설정을 결과와 함께 확인한다.

## SG2에서 비교하기

1. [Agentic 대시보드](../../README.md)를 실행하고 **연구 라이브러리**를 연다. **Baseline**에서 Direct와 Agentic을 선택한다. **NVIDIA Astranomy**에서 변형 조건을 추가하거나 **Apple AMP1**에서 비교할 설정을 고른다.
2. **비교 실험 설정**을 누른 뒤 지시, 모델, 반복 횟수를 설정한다. 각 조합은 같은 초기 상태에서 시작한다.
3. **결과 비교**에서 영상과 시간을 확인한다. **실행 기록 → 입출력**에서 호출별 이미지와 응답을 확인한다. `result.json`의 `astranomy`는 적용된 조건, `turns[].images`는 첨부 순서, `proposal`은 모델 제안, `plan`은 실행기용 절대 좌표를 담는다.

저장소 루트에서 다음 명령으로도 같은 지시를 세 설정에 한 번씩 실행할 수 있다. `--instruction`을 지정하면 선택한 모델을 실제로 호출한다.

```bash
python -m vai_robotics.agentic --preset direct --preset agentic --preset amp1 \
  --model gpt-6.3-astra --instruction '티셔츠를 뒤집어줘'
```

### 관측과 동작

[SG2 정책](sg2.py)은 15 Hz로 제어하며 추론 중에는 물리를 멈춘다. 이미지 한 시점은 좌측·우측·왼손 손목의 384 × 216 이미지 3장이다. 과거 시점은 제어 스텝으로 계산하며 아직 없는 관측은 생략한다. 새 지시마다 이력은 비운다.

- **Direct**는 현재와 7·14스텝 전의 이미지, 관절 19개와 양손 집게 상태를 보낸다. 예를 들어 15스텝을 실행한 뒤에는 1·8·15스텝의 이미지 9장과 각 시점의 상태가 들어간다. 기본 설정에서는 이전 대화를 유지하지 않는다. 한 번에 절대 목표 3~15개를 받고 손마다 스텝당 최대 20 mm로 이동을 제한한다.
- **Agentic**은 한 번에 양손 목표 하나를 지정하고 1~5스텝에 걸쳐 보간한다. 기본 Codex 설정은 대화 유지다. 새 관측 이미지 세 장과 최신 자세를 추가하고 조건에 따라 추적 오차와 거부 사유도 전달한다.
- `agentic-text`, `agentic-visual`, `agentic-recent-images`, `agentic-recent`는 매번 선택한 내용만 전달한다. Chat Completions는 전체 이력 조건에서도 전달할 이력을 매번 첨부한다.
- SG2에서 모델은 양손 집게 중심 위치를 mm로 지정하고 그리퍼를 0으로 열거나 1로 닫는다. 방향은 역기구학이 정한다. 기존 Safety Box와 관절·충돌 검사를 거치며, 모델에는 천의 정점과 파지 여부를 알려주지 않는다.

### SG2용 프리셋 21개

|프리셋 ID|비교 조건|
|---|---|
|`direct`, `agentic`|위 두 기본 조건|
|`direct-now`, `direct-wide`, `direct-dense`|각각 현재만, 29·14·0스텝 전, 29·21·14·7·0스텝 전|
|`direct-long`, `direct-legacy`|한 호출에 목표 16~32개 또는 1~15개|
|`direct-base`, `direct-gripper`, `direct-camera`|기하 정보 제외, 그리퍼만, 카메라만. 기본은 둘 다 제공|
|`direct-relative`, `direct-delta`|관측 시 손 좌표계에서 각각 현재 위치 또는 직전 목표 대비 변위|
|`direct-xhigh`|기본 추론 강도 `medium`을 `xhigh`로 변경|
|`agentic-text`, `agentic-visual`|과거 이력에서 응답만 또는 이미지만 유지. 현재 이미지와 집게 상태는 항상 포함|
|`agentic-recent-images`, `agentic-recent`|30·15·0스텝 전의 이미지에 각각 전체 응답 또는 두 과거 시점까지의 가장 최근 응답을 추가|
|`agentic-base`, `agentic-no-feedback`|각각 기하 정보 또는 직전 목표 추적 오차와 그리퍼 피드백 제외|
|`agentic-no-plan`, `agentic-discourage`|각각 계획 요청 문구 생략 또는 계획 작성 억제|

SG2 티셔츠 SIM의 Agentic은 기본 120회이고 마지막 호출도 움직일 수 있다. SG2 Direct는 12회 호출과 64개 경유점까지 허용한다. SG2 연구 프리셋은 Chat Completions에 `max_completion_tokens=8192`를 요청한다. 로컬 Codex CLI에는 같은 토큰 상한을 강제하지 않는다.

## DROID로 원본 벤치마크 실행하기

**연구 라이브러리 → 원본 벤치마크 → NVIDIA Astranomy**에서 34개 설정 중 하나와 과제를 고른 뒤 **스크립트 저장**을 누른다. 다운로드만 하면 모델을 호출하지 않는다.

1. [NVIDIA 설치 안내](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab)에 따라 전용 RoboLab 환경과 데이터를 준비한다. 이 프로젝트의 기준 커밋은 `364f1b8888b6e15f45a87bc918f815cc5ac845ab`이다. [Apple과 공유하는 과제 목록 및 버전 차이](../../benchmarks/robolab/README.md)를 확인한다.
2. 아래 정책별 의존성을 준비한다. RoboLab 저장소 루트에서 환경을 활성화한 뒤 `bash 파일명.sh`로 실행한다. 실제 실행에는 모델 사용료가 발생할 수 있다. 결과는 RoboLab의 `output/astranomy/<프리셋>/<과제>/seed-<시드>/`에 저장된다. 같은 조합을 반복할 때는 이전 결과를 별도로 보관한다.

|정책|준비와 추가 조건|
|---|---|
|[Direct API](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native/direct_api)|OpenAI 호환 API의 `OPENAI_API_KEY`와 필요시 `OPENAI_BASE_URL`을 설정한다. 관절 목표, 관절 B-spline, 모호한 지시와 모델 변경을 지원한다. 공급자별 모델 이름은 `--model`로 지정한다.|
|[Agentic](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native/agentic)|GPT-6 Astra에 접근할 수 있는 전용 `CODEX_HOME`을 준비한다. 관절 목표, 선택 도구 허용, 모호한 지시와 시범 영상 조건이 있다. 영상은 개별 과제와 `demo/manifest.json`을 준비하거나 `--demo`로 경로를 지정한다.|
|[Orchestrated](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native/orchestrated)|Cosmos3-Nano-Policy-DROID 서버 주소는 기본 `ws://localhost:8000`이며 `--uri`로 바꿀 수 있다. Astra가 제안 중 최대 15스텝을 검토한다. 실행 프로세스에서만 Astra용 이미지 긴 변을 384픽셀로 설정한다.|

[CLI](native.py)도 저장소 루트에서 사용할 수 있다. 첫 명령은 30개 과제의 스크립트를 저장한다. 둘째 명령의 `--run`은 지정한 RoboLab의 `.venv/bin/python`으로 한 과제를 시드 0에서 실제 실행한다. 다른 인터프리터는 `--python`으로 지정한다.

```bash
python -m vai_robotics.agentic.research.astranomy.native --preset direct --task ablation30 > direct.sh
python -m vai_robotics.agentic.research.astranomy.native --preset agentic \
  --task YogurtInBowlTask --seeds 0 --run ../RoboLab
```

공개판은 원문 당시와 초기화 및 시드 처리, Agentic의 진행률·성공 조건 입력, 호출 및 재시도 제한이 다르다. Agentic과 Orchestrated의 토큰 상한은 해당 런타임을 따른다. 같은 설정으로 실행해도 원문의 점수가 보장되지는 않는다.
