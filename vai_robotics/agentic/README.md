# Agentic · 로봇 조작 연구 대시보드

자연어로 지시하고 **과제 × 정책 × 모델** 조합을 관찰하는 로봇 실험실이다. 기본 환경은 FFW-SG2 양팔의 MuJoCo 티셔츠 조작이다. [Tabletop](benchmarks/tabletop/README.md)에서는 PyBullet의 UR5e가 블록과 그릇을 조작한다. RoboLab에서는 Isaac Sim의 DROID로 120개 과제를 선택할 수 있다. 세션 대화에서 모델이 본 이미지, 프롬프트, 응답, 도구 호출과 실제로 움직인 구간을 함께 확인한다.

## 시작하기

[저장소의 Python 3.12 환경](../../SETUP.md), Node.js 22.12 이상과 npm을 준비한다. 기본 모델은 Codex `gpt-6.3-astra`다. 아래 명령은 모두 저장소 루트에서 실행한다.

```bash
conda activate ri_motion_v5_py312
python -m pip install -r vai_robotics/agentic/requirements.txt
npm --prefix vai_robotics/agentic/dashboard ci
npm --prefix vai_robotics/agentic/dashboard run build
codex login status
python -m vai_robotics.agentic
```

[실험실 열기](http://localhost:8767/) · [비교 실험](http://localhost:8767/#batch) · [연구 라이브러리](http://localhost:8767/#library) · [실행 기록](http://localhost:8767/#gallery) · [결과 비교](http://localhost:8767/#compare)

- `dashboard/dist/`는 Git에서 제외한 빌드 결과다. 처음 설치하거나 React 코드를 변경하면 빌드하고, 이후에는 Python 서버만 시작하면 된다. 개발 서버와 프런트엔드 검사는 [대시보드 안내](dashboard/README.md)를 따른다.
- 이 PC에서만 접속할 수 있다. 포트는 `--port`, 기록 위치는 `--output`으로 바꾼다. 기본 경로 `logs/ai_worker/`를 유지해 기존 기록도 읽는다. 종료할 때는 터미널에서 Ctrl+C를 누른다.
- [Codex CLI](https://developers.openai.com/codex/cli/)에 로그인하지 않았다면 `codex login`을 실행한다. 서버는 `AI_WORKER_CODEX`로 지정한 실행 파일, 로컬 `.cache/ai-worker/codex/bin/codex`, PATH의 `codex` 순으로 찾는다. 계정에서 사용할 수 있는 모델을 선택한다. 호출에 실패해도 모델을 자동으로 바꾸지 않는다.
- Linux에서는 NVIDIA 장치가 보이면 EGL, 그 외에는 OSMesa를 쓴다. EGL 초기화가 실패하면 `libosmesa6` 설치 여부를 확인하고 `MUJOCO_GL=osmesa python -m vai_robotics.agentic`으로 시작할 수 있다.
- 모델 호출 시 지시와 선택한 관측이 모델 제공자에게 전송될 수 있고 사용량에 따라 비용이 발생할 수 있다. 실물 카메라에 민감한 정보가 담기지 않도록 확인한다.

## 실험실에서 한 번 실행하기

1. **새 세션 → 실행 환경**에서 티셔츠 조작, 양팔 제어, Tabletop, RoboLab 중 하나를 고른다. RoboLab은 과제명·지시·태그로 검색하고 시드와 지시문 유형을 선택한다. [RoboLab 설치](benchmarks/robolab/README.md)에는 Docker와 GPU가 필요하다.
2. **단일 실행**에서 실행 모델과 정책 프리셋을 선택한다. 티셔츠와 Tabletop, RoboLab, [실물 SG2](#실물-연결)에서 정책을 바꿀 수 있다. 직접 설정의 기본 관측은 현재 카메라와 관절값이다. 관절값은 새 세션에서 끌 수 있다.
3. **작업 지시**를 작성하거나 Tabletop 또는 RoboLab 과제의 문장을 확인한 뒤 **실험 실행**을 누른다. SIM에서만 Ctrl+Enter 또는 ⌘+Enter로 실행할 수 있다. SIM의 Agentic 정책은 이때 [호출 한도](#한도와-동작-형식)를 변경할 수 있다.
4. 같은 SG2 세션에서는 자세와 천 상태가 이어진다. SG2에서 정책을 바꾸거나 새 세션을 만들면 SIM을 초기화한다. Tabletop과 RoboLab은 실행마다 선택한 시드로 환경을 다시 만든다. 저장된 실행은 서버를 재시작해도 남는다.

### 정책별 이력

- **Agentic · 전체 이력**은 Codex 모델에서 실행마다 독립된 스레드를 열고 다음 턴에 새 관측을 추가한다. SG2는 `codex exec resume`, DROID는 NVIDIA 실행기의 Codex App Server를 쓴다. Chat Completions에서는 공개 이력을 요청에 명시적으로 넣는다.
- 이력을 제한하는 Agentic 네 설정은 선택된 텍스트와 이미지만 전달한다. Direct는 프리셋의 관측 시점을 사용한다. 전체 대화를 자동으로 붙이지 않는다.
- AMP1은 한 실험 동안 Python 커널을 유지한다. 첫 입력은 텍스트다. 선택한 센서를 에이전트가 조회하며, 표시를 요청한 이미지가 도구 응답에 첨부된다. Codex는 전용 스레드 하나에서 도구 호출 ID별로 결과를 받고 Chat Completions에서는 도구 이력을 다시 보낸다.
- **Codex 대화 유지** 스위치와 `--persistent` 옵션은 직접 설정의 Codex 시뮬레이션에서 선택한다. 다른 정책은 이력 방식을 자동으로 정한다. 실험 간에 스레드를 공유하지 않는다.
- 공개 입력과 출력, 스레드 ID와 재개 여부를 기록한다. 모델 내부의 비공개 추론은 수집하지 않는다. Codex 자체의 로컬 기록에도 이미지와 대화가 남을 수 있다.

### 실시간 화면과 세션 대화

- SG2의 **3D**에서 드래그로 시점을 회전하고 휠로 확대한다. 회전 화살표로 기본 시점을 복원한다. **카메라**를 누르면 현재 영상으로 전환한다. WebGL을 이용할 수 없는 브라우저에서도 카메라를 볼 수 있다.
- 실행 중에는 왼쪽에 로봇 화면, 오른쪽에 **세션 대화**가 표시된다. 위로 스크롤하면 읽는 위치를 유지한다. **최신 대화**로 돌아오면 자동으로 스크롤한다. 각 턴에 첨부된 이미지가 먼저 보인다. 이어서 도구 이름, 코드, 반환값과 호출 인자를 확인할 수 있다.
- **프롬프트 보기**로 응답을 기다리는 동안 이미 보낸 내용을 확인한다. 답변의 **입출력**에서 같은 턴의 첨부 이미지와 원문을 확인한다. **실행 계획**은 모델 출력을 해석한 명령을 보여주고, **실행 결과**에는 관측된 값이나 거부 사유가 담긴다. 화살표로 이전·다음 턴을 탐색하고 **대화**로 돌아온다.
- 작업이 끝나면 **실행 설정**으로 돌아가거나 다음 작업 지시를 입력한다. **영상 저장 중**에도 새 지시, 세션 시작, 평가가 가능하다. 동작 영상과 전체 영상은 인코딩이 끝나면 자동으로 표시된다.

## 연구 설정과 모델 비교하기

[Tabletop 설치 및 실험 안내](benchmarks/tabletop/README.md)에 따라 환경을 준비한다. **연구 라이브러리 → Tabletop 기준 과제 열기**로 시작하면 정책, 지시와 기준 시드가 채워진다. **설정 편집**에서 조건을 바꾸고 **기준과 1:1 비교**를 누르면 기존 기준과 변경값이 나란히 등록된다.

1. **비교 실험**에서 정책과 모델을 복수 선택한다. **연구 라이브러리**에서도 정책 조합을 고를 수 있다. Tabletop과 RoboLab은 **과제 추가**로 현재 과제 외에 여러 과제를 선택한다. 추가 과제마다 고유한 지시가 채워진다.
2. 과제 수 × 조건 수 × 모델 수 × 초기 배치 수 × 반복 횟수로 총실행 수를 계산한다. 반복은 조합당 최대 10회다. Tabletop에서는 서로 다른 배치 1~50개로 최대 1,200회까지 비교할 수 있다. 다른 SIM의 일괄 실행 한도는 30회다.
3. **비교 실행**은 각 조합을 초기화해 순차 실행한다. **결과 비교**에서 평균 호출 수, 모델 대기 시간과 동작 시간을 확인하고 영상을 동시 재생한다. **실행 기록**에서 2~4개를 선택해 비교할 수도 있다.
4. 입력, 지시, 정책 설정, 모델, 이력, 실행기, 과제 버전, 시드, 한도별로 집계한다. 여러 배치를 지정한 비교 묶음은 같은 과제와 시드 범위별로 통합한다. 시간 평균은 완료 후 영상 처리가 끝난 실행을 대상으로 한다. **과제 성공 / 판정**은 시뮬레이터의 과제 조건을 충족한 횟수와 판정이 있는 횟수다. 수동 평가는 사용자가 평가한 기록으로 따로 계산한다.

5. [바로 불러올 수 있는 실험 3개](benchmarks/tabletop/README.md#바로-불러올-수-있는-실험)를 제공한다. Tabletop **비교 설정 저장**으로 JSON을 내려받는다. 파일을 **비교 실험**에서 열거나 CLI에서 `--plan 경로`로 검증할 수 있다. CLI에 `--run-task`도 지정해야 모델을 호출한다.

### 연구 라이브러리

|정책|RoboLab · DROID|티셔츠 SIM · FFW-SG2|
|---|---|---|
|[Direct](research/astranomy/README.md)|NVIDIA의 관측과 동작 묶음 도구를 사용한다.|현재와 7·14스텝 전의 관측으로 양손 목표 3~15개를 낸다.|
|[Agentic](research/astranomy/README.md)|NVIDIA의 Agent-EEF 세션에서 목표를 정하고 1~5스텝 실행한다.|양손 목표 하나를 1~5스텝에 걸쳐 실행한다.|
|[AMP1](research/amp1/README.md)|Apple의 시스템 지침, 샌드박스 Python 커널과 로봇 SDK를 사용한다.|세션 내 Python에서 에이전트가 조회할 카메라를 고르고 양손 동작을 검사·실행한다.|
|[SayCan](research/saycan/README.md)|동작 후보를 생성·검사한 뒤 언어 점수와 실행 가능성을 결합한다.|두 손의 경유점을 동작 후보로 사용한다.|
|[Inner Monologue](research/inner_monologue/README.md)|물체 목록과 실행 뒤의 시각 피드백을 계획기에 전달한다.|천의 현재 상태에서 직전 동작과 하위 목표를 평가한다.|
|[Code as Policies](research/code_as_policies/README.md)|관측과 제어 API를 사용하는 프로그램과 하위 함수를 생성한다.|로컬 Python의 `ep`를 통해 양손 경유점을 검증·실행한다.|

RoboLab 연구 정책에는 각 연구 실행기가 구성한 요청을 사용한다. 대시보드에서 공통 언어, 작업 전략, 실험 설정을 프롬프트에 덧붙이지 않는다. Codex 자체가 환경 안내와 도구 설명을 제공하며 제공자별로 메시지 형식이 달라진다. 티셔츠와 실물 SG2의 AMP1은 [Apple 원본 지침과 같은 SG2 하네스](research/amp1/README.md#sg2와-tabletop의-로컬-실행)를 사용한다. 로컬 AMP1은 먼저 `python -m vai_robotics.agentic.research.setup --amp1-perception`으로 설치한다. 로컬 AMP1과 Code as Policies는 모델의 Python을 Linux 격리 프로세스에서 실행한다. 시스템 Python과 bubblewrap이 필요하다. [설치 안내](benchmarks/tabletop/README.md#환경-준비)를 참고한다.

대시보드의 개별 실행은 선택한 모델로 한 번씩 평가한다. 연구마다 [고정한 RoboLab 버전과 초기화 방법](benchmarks/robolab/README.md)이 달라 동일 시드가 동일한 장면을 보장하지 않는다. 논문의 모델과 전체 반복 설정이 필요하면 **연구 라이브러리 → 원본 벤치마크**에서 Bash 스크립트를 저장한다. 스크립트는 각 연구의 외부 저장소에서 실행하며 다운로드 시에는 모델을 호출하지 않는다.

## 직접 설정의 모델 입력

**새 세션**에서 실행 환경과 직접 설정의 입력 항목을 고른다. SG2에서 **기본값**은 이미지와 관절 위치, **이미지만**은 이미지 한 장을 보낸다. 직접 설정에서 토글을 모두 끄면 지시와 출력 규칙만 보낸다. SIM 연구 프리셋은 자체 입력 구성을 사용하며 RoboLab 연구에는 카메라가 필요하다. 실물용 정책은 세션에서 선택한 관측과 정책별 이력을 사용한다.

|CLI 입력 이름|모델에 전달하는 내용|
|---|---|
|`image`|현재 이미지 한 장. 티셔츠 SIM에서는 두 시점을 합친 화면|
|`joints`|리프트, 머리, 양팔과 그리퍼의 관절별 현재 위치. 리프트는 m, 나머지는 rad|
|`observation`, `wrist_bounds_mm`|각각 손목 좌표와 그리퍼 닫힘, 손목 Safety Box 경계값|
|`fingertips`, `table_z_mm`|티셔츠 SIM의 집게 좌표와 닫힘, 작업대 높이|
|`rows_mm`, `metrics`, `held`|각각 천의 3D 표본점, 면적·방향 통계, 양손 파지 여부|
|`simulation`|SIM 환경 설명. 티셔츠 SIM에서는 파지·물리 규칙도 포함|
|`history`, `executed`|각각 세션에서 완료한 최근 6건의 지시와 동작, 현재 작업에서 실행한 동작|
|`rejected_batch`, `budget`|각각 티셔츠 SIM에서 직전에 거부된 제안과 사유, 남은 호출·동작 횟수|

**세션의 이전 지시와 동작**에는 과거 관측 이미지가 포함되지 않는다. 손목과 집게 좌표에는 닫힘 비율도 포함되며 거부 사유에는 위반한 좌표가 들어갈 수 있다. [입력 선택](runtime/model_inputs.py)은 모델에 보내는 정보에만 적용된다. 관절 검사, 실물 제어 연결 확인, 호출 상한과 로컬 기록은 그대로 유지한다.

## CLI와 모델 연결

`--instruction`이나 `--run-task`를 주면 대시보드 없이 SIM 실험을 실행하고 종료한다. 환경을 생략하고 `--task`가 있으면 RoboLab, 과제 없이 `--preset`을 쓰면 티셔츠 SIM, 지시만 주면 양팔 제어를 선택한다. 아래 예시는 실제로 모델을 호출한다.

```bash
# 티셔츠 SIM에서 한 실험을 최대 180회까지 진행한다.
python -m vai_robotics.agentic --preset agentic --agentic-turns 180 --instruction '티셔츠를 접어 줘.'

# 두 과제에서 두 정책을 각각 실행한다. Agentic 실행마다 최대 240회까지 허용한다.
python -m vai_robotics.agentic --task BananaInBowlTask --task FruitsOnPlate3Task \
  --preset direct --preset agentic --agentic-turns 240 --seed 0 --run-task

# 한 모델에 같은 지시를 주고 세 가지 정책을 비교한다.
python -m vai_robotics.agentic --preset direct --preset agentic --preset amp1 \
  --model gpt-6.3-astra --instruction '티셔츠를 뒤집어 줘.'

# 같은 직접 설정으로 두 모델을 각각 두 번 실행한다.
python -m vai_robotics.agentic --scene shirt --inputs image joints \
  --model gpt-6.3-astra --model gpt-6.2-sol --repeats 2 \
  --instruction '티셔츠의 양쪽 소매를 안으로 접어 줘.'
```

- SG2의 직접 설정에서 `--inputs image`는 이미지만 보내고 `--inputs` 뒤에 값을 생략하면 센서 입력을 끈다. SG2 연구 프리셋은 입력 옵션을 직접 지정할 수 없다. 전체 옵션은 `python -m vai_robotics.agentic --help`로 본다.
- 이미지 입력을 지원하는 모델을 Codex 로컬 캐시에서 읽는다. Chat Completions 호환 서버는 아래처럼 연결하고 모델 목록 또는 CLI에서 `api/my-vision-model`을 고른다. 인증이 필요하면 `AI_WORKER_API_KEY` 환경변수를 설정한다. 직접 설정은 이미지와 JSON 출력을, RoboLab 연구 정책은 이미지와 함수 호출을 지원해야 한다. AMP1은 스트리밍 응답도 필요하다.

```bash
python -m vai_robotics.agentic --api-base http://127.0.0.1:8000/v1 --api-model my-vision-model
```

### 한도와 동작 형식

|실행 환경과 정책|기본 호출 한도|동작 범위|
|---|---:|---|
|티셔츠 · Agentic 계열|120회|마지막 호출까지 한 번에 양손 목표 1개|
|RoboLab · Agentic 계열|240회|목표당 최대 5스텝, 과제 종료 시 중단|
|티셔츠 · 직접 설정, Direct|12회|최종 평가 포함, 양손 경유점 64개|
|티셔츠 · AMP1|120회|실물과 동일하게 기본 120개, 셀당 최대 8개|
|Tabletop · Direct, AMP1|각 15회, 120회|호출 한도와 같은 수의 집기 동작|
|SIM · SayCan, Inner Monologue, Code as Policies|전체 300회 이내|기본 선택 5회, 계획 15단계, 코드 생성 24회. 정책별 설정에서 조절|
|RoboLab · 직접 설정|40회|최대 600스텝, 과제 종료 시 중단|
|RoboLab · Direct|40회|실행기가 정한 동작 묶음과 과제 스텝 한도|
|RoboLab · AMP1|600회|Apple의 6시간 제한과 과제 스텝 한도|
|양팔 제어 SIM|8회|24개|
|실물 SG2|120회|전체 기본 120개. 요청당 Agentic 1개, AMP1 최대 8개, Direct와 직접 설정 최대 12개|

실물 SG2와 티셔츠 AMP1에서는 **단일 실행 → 모델 호출 한도**와 **전체 동작 한도**를 각각 1~1,000으로 지정한다. HTTP는 `POST /api/run`의 `real_turns`, `real_steps`를 사용한다. 설정값은 해당 실행에만 적용하고 대시보드는 새로고침할 때까지 입력값을 유지한다. 로컬 AMP1은 도구 결과를 모델에 보낼 때마다 한 번씩 호출한다. 한 Python 셀에서 여러 `show`와 `ep.preview`를 사용할 수 있다. 동작 수는 실행한 경유점과 그리퍼, 자세 유지, 복귀 동작을 센다. 두 한도는 금액을 제한하지 않는다.

**Agentic 호출 한도**에 1~1,000 사이 정수를 입력한다. 단일 실행과 비교 실험은 같은 브라우저에서 환경별 값을 공유한다. 새로고침하면 기본값으로 돌아간다. CLI는 `--agentic-turns N`, HTTP는 `POST /api/run`의 `agentic_turns`로 정한다. 비교 실험에서는 Agentic 계열의 각 실행에만 적용한다.

횟수는 정책 요청 단위다. 실행 전 거절된 요청과 재시도도 센다. Codex 한 턴 안에서 도구 응답을 처리하는 동안 모델 제공자 요청이 여러 번 일어날 수 있다. 별도 금액 한도는 없으며 사용량과 시간은 늘어날 수 있다. [NVIDIA 공개 설정](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/policies/ai_native/agentic/run_config.py#L73)의 기본값은 결정 150회다. 대시보드에서 150회를 선택해도 재시도 집계 방식은 다를 수 있다.

실제로 적용한 값은 `result.json`의 `limits`에 저장한다. 호출 한도에 도달하면 `stop_reason=turn_limit`을 기록한다. CSV에는 `turn_count`, `turn_limit`, `step_limit`, `stop_reason`을 포함한다.

#### 티셔츠 SIM

작업별로 미리 정한 접기나 뒤집기 동작은 없다. [직접 설정](simulations/shirt/control.py)에서는 모델이 양손의 경유점을 `left`, `right`, `seconds`로 지정한다. 각 손은 [X, Y, 높이, 닫힘 비율]을 절대값으로 받는다. X는 로봇 전방 180~630 mm, Y는 로봇 왼쪽이 양수인 −315~315 mm, 높이는 작업대 표면에서 6~430 mm다. 닫힘은 0~100%, 시간은 0.16~4초다. 프리셋별 동작 형식은 각 연구 안내를 따른다.

[티셔츠 시뮬레이터](simulations/shirt/simulation.py)는 경유점 사이를 보간하고 역기구학, 손목 Safety Box, 관절 한계와 자체 충돌을 검사한다. 응답의 모든 경유점이 검사를 통과한 뒤에만 실행한다. 집게를 천의 정점에서 18 mm 이내에 두고 95% 이상 닫으면 감쇠 스프링으로 연결하고, 95% 미만으로 열면 놓는다. [MuJoCo flex](https://mujoco.readthedocs.io/en/3.6.0/XMLreference.html#body-flexcomp)로 한 겹의 천을 계산한다. 이 파지 모델은 실물 마찰을 검증하지 않는다.

#### 양팔 제어 SIM과 실물

고정 베이스 기준 +X는 전방, +Y는 로봇 왼쪽, +Z는 위다. 각 동작은 왼손·오른손·양손 중 대상을 지정한다. 양팔 제어 SIM은 물체 파지 물리, RGB-D 물체 위치 추정과 이동 베이스 제어를 지원하지 않는다. 중지나 오류가 발생해도 자동으로 초기 자세로 복귀하지 않는다.

|동작|값과 의미|
|---|---|
|`move`|손목 방향을 유지하는 상대 이동 [x, y, z] mm. 벡터 크기 120 mm 이하|
|`rotate`|월드 좌표계 회전 벡터 [rx, ry, rz] 도. 한 번에 30° 이하|
|`grip`|그리퍼 절대 닫힘 비율 [0~100]. 0은 열림|
|`restore`|선택한 팔과 그리퍼를 이번 지시 시작 시점으로 복귀|

## 실행 기록과 모델 입출력

- **실행 기록**의 상세 화면에서 한 번의 추론으로 생성한 동작을 한 구간으로 본다. 재생 버튼을 누르면 첫 동작으로 이동하며 **동작**을 펼치면 개별 명령과 실행 결과를 확인할 수 있다. **동작만**과 **전체**를 전환하고 0.5~4배속으로 재생할 수 있다. **성공**과 **실패**는 사용자 평가이며 모델의 자체 판단과 따로 기록한다.
- 영상을 보면서 대화의 **입출력**을 펼치거나 추론 번호로 이동한다. 선택한 턴의 첨부 이미지, 프롬프트, 응답 원문과 실행 결과를 함께 확인한다. 지속형이면 이전 턴 수와 이전에 첨부한 이미지 수도 표시한다. **상태 JSON**, **출력 스키마**, **JSON**은 속성별로 접거나 펼칠 수 있다. **복사**는 현재 탭 전체를 복사한다. 원문이 없던 과거 기록은 남은 정보로 만든 **복원본**으로 표시한다. JSON 뷰어는 npm 의존성 [json-formatter-js](https://github.com/mohsen1/json-formatter-js)를 대시보드에 포함해 빌드한다.
- 직접 설정과 구조화된 요청은 `turns[].raw.input`과 `raw.output`에 텍스트를 기록한다. 도구 이력과 Completion 요청은 `raw.request_file`에 연구 실행기의 요청을 압축 저장하고 응답은 `raw.output`에 기록한다. **입출력**은 요청을 자동으로 불러온다. 이미지 본문은 파일명으로 치환한다. Codex 응답은 공개 메시지와 도구 호출을 조합한 기록이다. 인증 헤더와 모델 내부 추론은 저장하지 않는다.

제어가 끝나면 메타데이터와 궤적을 먼저 확정하고 별도 작업 스레드에서 영상을 저장한다. `video_status`는 `encoding`, `ready`, `failed`로 구분한다. 저장 실패 사유는 `video_error`에 남는다. CLI 일괄 실행과 정상 종료는 남은 저장 작업까지 기다린다. 인코딩 도중 프로세스를 강제로 종료하면 임시 프레임이 사라지므로 다음 시작 시 해당 영상은 저장 실패로 표시한다.

기본 저장 위치는 `logs/ai_worker/<작업 ID>/`다. **실행 기록**에서 **전체 CSV**를 받고 각 작업 상세에서 JSON, MP4, 관절 기록과 티셔츠 궤적을 내려받을 수 있다.

|파일|내용|
|---|---|
|`result.json`|그룹, 세션, 연구, 프리셋, 모델, 지시, 입력과 응답, 계획, 실행 결과, 시간, 평가|
|`observation-N.jpg`, `policy-<스텝>-<시점>.jpg`|직접 설정 또는 SG2 프리셋에서 첨부한 이미지|
|`request-N.json.gz`, `input-<SHA256>.*`|연구 실행기의 요청과 원본 관측 이미지. 같은 이미지는 한 번 저장하고 첨부 순서는 유지한다.|
|`joints.jsonl`|시각, 동작 번호, `joint_names` 순서의 관절 상태|
|`full.mp4`, `motion.mp4`|전체 작업과 관절 변화가 기록된 구간만 연결한 영상. 동작이 없으면 후자는 생성하지 않음|
|`trajectory.npz`, `final.jpg`|티셔츠 SIM의 시각, 관절, 천 정점·삼각형 인덱스와 마지막 화면|

`model_s`는 CLI 시작과 통신을 포함한 응답 대기 시간의 합, `motion_s`는 동작 영상 길이, `full_s`는 전체 영상 길이다. 티셔츠 영상은 H.264 1920×1080으로 직접 설정은 25fps, 연구 설정은 15fps다. 추론 중에는 물리를 멈추며 전체 영상 시간은 물리 시간에 모델 응답 대기를 더한다. `cloth_metrics.back_up_pct`는 뒷면이 위로 향한 면적 비율이고 `flat_back_up_pct`는 법선의 Z 성분이 −0.8 미만인 부분만 센다. `area_cm2`는 작업대에 투영한 면적이다.

양팔 제어 SIM과 REAL은 H.264 15fps다. REAL의 동작 구간은 팔 0.003 rad, 그리퍼 0.006 rad 이상의 누적 변화를 기준으로 잡는다. 카메라와 상태를 PC 수신 시각으로 맞추므로 통신 지연과 작은 움직임은 구간 경계에 영향을 줄 수 있다.

## 손목 Safety Box

세 환경에서 기존 [SG2 정책의 Safety Box](../../VR_teleoperation/package/safety_box.py)를 사용한다. 서버 시작 시 설정을 읽는다. 카메라 화면의 **Safety Box**를 누르면 양쪽 손목의 한계를 mm로 볼 수 있다. 실행 기록에는 `wrist_bounds_mm`를 저장하고, 직접 설정에서 **손목 Safety Box 좌표**를 켰을 때 모델에 보낸다. 각 축은 [하한, 상한] 순서이며 `null`인 쪽은 제한이 없다.

- 시작 자세와 경로 중간의 관절 보간 지점마다 순기구학으로 양쪽 손목을 검사한다. 경계 밖이면 해당 응답에서 생성한 팔 동작 계획 전체를 거부한다. 티셔츠 SIM도 모든 경유점과 그 사이의 보간 자세를 미리 검사한다.
- REAL은 각 계획을 실행하기 직전에 실측 자세와 첫 경로를 다시 검사한다. 제어권을 획득하거나 명령을 보낼 때마다 실측 자세와 최종 전송 자세를 확인한다. 위반이나 계산 오류가 발생하면 추가 동작 명령을 차단하고 정지와 제어권 해제를 요청한다. 화면과 `result.json`에 해당 손목과 위반한 좌표가 표시된다.
- **경계는 SG2 제어 좌표계에서 각 손목의 한 점에 적용된다.** 현재 양팔 모두 전방(+X) 상한이 없다. 손가락 끝과 팔 전체의 위치, 검사 지점 사이의 연속 궤적, 실제 작업대나 사람과의 간격은 보장하지 않는다. AMP1이 추정한 작업면 높이는 인식에만 사용하며 경로 검사에 반영되지 않는다.
- [측정 스크립트](../../VR_teleoperation/scripts/live_fk_monitor.py)는 원본 모델의 `base_link` 높이 0을 사용하고, [고정 베이스 장면](../../VR_teleoperation/package/fixed_quest_scene.py)은 같은 자세에서 Z가 10 mm 더 높다. 손목 경계값, 장착한 손가락의 실제 형상과 작업면의 위치·기울기·모서리를 한 좌표계에서 검증해야 한다. 추정 깊이와 소프트웨어 손목 검사만으로 실물 실행의 안전을 판단할 수 없다.

**실물 작업대 높이**는 실물 정책과 일반 Bringup에서 손목 검사에 추가된다. 서버는 시작할 때 실행 기록 루트의 `sg2-table.json`을 읽는다. `--sg2-table 경로`를 지정하면 해당 파일이 없거나 형식·로봇 주소가 다를 때 시작을 중단한다. 옵션과 기본 파일이 모두 없으면 작업대 높이 검사는 꺼진다. 설정은 설치별 로컬 파일이며 Git에 포함하지 않는다.

실물 세션의 **Safety Box**와 실행 안내에서 적용 여부를 확인한다. `sg2_control` 기준으로 양팔과 그리퍼 각 부위의 충돌 형상 최저점이 `top_mm + clearance_mm` 이하면 차단한다. 수평면을 모든 X·Y에 적용하며 기울기는 추정하지 않는다. 이 값은 모델 프롬프트와 SIM에는 들어가지 않는다. 각 실험의 실제 설정은 실행 기록의 `sg2_table`에 저장한다.

실물 정책과 일반 Bringup은 미리보기부터 실행까지 같은 손끝 하한을 사용한다. `fingertip_clearance_mm`을 지정하면 양쪽 그리퍼의 손끝 링크 네 개(`l2`, `r2`)는 `top_mm + fingertip_clearance_mm`보다 높아야 한다. 생략하면 모든 부위에 기본 여유가 적용된다. **0 mm는 모형에서 상판과 같거나 더 낮은 지점만 차단하므로 실제 손끝이 상판에 닿을 수 있다.** 측정 오차, 상판 기울기, 실물의 정지거리를 보상하지 않는다. 설치가 바뀌면 실물 실행 전에 기준을 다시 확인한다.

손목 Safety Box는 손끝 설정과 독립적이다. 접기와 펼치기는 아래의 책상 보호 구역을 별도로 검사한다.

## 실물 연결

프리드라이브 중 관절 위치를 확인하려면 [SG2 원시 관절값 읽기](robots/sg2/RAW_JOINTS.md)를 참고한다.

**단일 실행 → Apple AMP1 → AMP1 관측 조건**에서 RGB, RGB+C, RGB+C+D, RGB+C+D+T를 선택한다. [실험 조건과 로컬 인식 모듈 준비](research/amp1/README.md#관측-조건-선택)를 참고한다.

실물의 보정값과 깊이는 AI Worker 컨테이너에서 이미 발행하는 ROS 2 카메라와 TF를 구독한다. 조작 PC에서 로봇 IP로 해석되는 SSH 호스트를 지정한다. 등록된 호스트 키와 비대화식 SSH 인증이 필요하다. 아래의 `AGENTIC_SG2_ROS_VIDEO=1`은 미리보기와 녹화도 ROS로 받는다. 기존 ZMQ 카메라 스트림을 유지하려면 그 줄을 생략한다.

```bash
export AGENTIC_SG2_SENSOR_SSH=robot-host.local
export AGENTIC_SG2_ROS_VIDEO=1
python -m vai_robotics.agentic --robot-ip 192.168.6.2 --camera head
```

**센서 확인**에서 선택한 카메라의 해상도·깊이 출처·유효 비율과 SG2 상태 수신 여부를 확인한다. 헤드의 ZED 좌우 영상으로 추정한 깊이와 카메라에서 직접 받은 깊이를 구분한다. 손목 깊이가 색상 영상만 제공되면 D, T 조건에서 손목을 해제한다. 같은 시점으로 비교하려면 RGB와 RGB+C에서도 손목을 해제한다. SG2 상태가 `no_feedback`이면 카메라가 보여도 실물 동작을 시작할 수 없다.

[기존 SG2 worker 설정](../../VR_teleoperation/docs/WORKER_SETUP.md)에 따라 strict JSON inbound와 outbound를 사용한다. ZMQ 카메라를 받으려면 로봇에서 기존 outbound에 `--meta`를 추가한다. 다른 제어 세션을 종료하고 실제 네트워크 주소를 확인한다.

```bash
# 로봇 컨테이너에서 기존 outbound 대신 실행
SG2_FIXED_QUEST=1 python3 /root/ros2_ws/src/ai_worker/zmq/outbound.py --meta

# 조작 PC에서 실행
python -m vai_robotics.agentic --robot-ip 192.168.6.2 --camera head
```

- 실기 옵션을 지정해도 처음에는 SIM이다. **실험실 → 새 세션 → 실물 FFW-SG2**에서 실물 환경 확인란을 체크하고 **세션 시작**을 누른다. 세션 시작 자체로 로봇은 움직이지 않는다. 상태 포트는 5560, 명령 포트는 5561이다. 주 카메라는 `--camera`로 선택한다. `head`는 5570, `wrist_left`는 5571, `wrist_right`는 5572다.
- 실물 **Apple AMP1**은 첫 입력에 카메라 영상을 첨부하지 않는다. **에이전트가 조회할 수 있는 카메라**에서 손목별 접근을 설정한다. 주 카메라와 선택한 손목 카메라를 에이전트가 `ep.rgb`로 읽을 수 있다. `show` 또는 `view_image`로 지정한 이미지만 모델에 전달한다. 세션 카메라 입력을 끄면 이미지를 조회할 수 없다. 새 연구 정책 세 가지에서도 사용할 손목 카메라를 선택할 수 있다.
- 가로로 들어오는 손목 영상은 그리퍼가 아래에 오도록 반시계 방향으로 90도 회전한다. 실행 중 왼쪽 화면에서 카메라를 바꿔 볼 수 있다. 세션 대화와 상세 화면에는 실제로 첨부한 이미지와 시점이 표시된다. `result.json`의 `camera_views`와 턴별 `context.image_views`에 순서를 기록하고 MP4는 주 카메라로만 만든다. 선택한 카메라의 영상이 끊기면 실행을 중단한다.
- **단일 실행 → 정책 프리셋**에서 선택한다. 실물 SG2용으로 바꾼 정책들은 같은 손목·그리퍼 명령을 사용한다. Direct는 최근 최대 3회의 관측으로 동작 묶음을 생성한다. Agentic은 한 동작씩 실행하며 매번 다시 관측할 수 있다. AMP1은 `python`, `view_image`, `finish_episode`, `submit_report`를 사용한다. `ep.preview`는 이동 없이 경로만 검사한다.
- 작업 공간과 물리 비상 정지 수단을 확인한 후 **실물 연속 실행**을 누른다. 한 지시 안에서 검사에 통과한 계획은 추가 승인 없이 실행된다. 정책 변경 시 기존 세션, 관측 설정과 실제 자세를 유지한다. 비교 및 자동 반복은 SIM에서만 지원한다.
- 실물 SG2가 대기 중일 때 관측 화면 아래 **Bringup 자세로 복귀 → 실물 복귀 시작**을 누르면 [AI Worker의 Initial pose](../../VR_teleoperation/package/vr_buttons.py)로 돌아간다. **양쪽 그리퍼가 열리므로 물체가 떨어질 수 있다.** 양팔, 리프트, 머리 기울기를 복귀시키고 머리 좌우 방향은 유지한다. 실측 자세에서 목표까지의 관절 경로에 충돌 검사와 Safety Box를 적용한다. 이미 허용 오차 안에 있거나 경로가 거부되면 이동하지 않는다. 회전 관절은 최대 10°/s, 리프트는 최대 0.05 m/s를 요청한다. 복귀는 모델 호출이나 실험 기록 없이 실행되며 아래의 정지 및 화면 연결 조건이 동일하게 적용된다.
- 양팔과 그리퍼가 **Reset 최종 자세**에 있으면 Bringup 창에 펼치기 경로가 표시된다. `shutdown4 → shutdown3 → shutdown2 → shutdown1 → Bringup` 순서로 접기 경로를 되짚고 마지막 구간에서 리프트와 머리 기울기를 복귀시킨다. 로봇의 기본 기동 순서는 손목이 뒤쪽 X 경계를 넘기 때문에 이 경로를 사용한다. 손목은 로봇 중심에서 양쪽으로 각각 약 691 mm까지 벌어진다. 팔꿈치와 손가락도 지나갈 공간, 실제 책상 위치, 빈 그리퍼와 물리 E-stop을 확인하고 **실물 펼치기 및 복귀 시작**을 누른다. 확인 후 시작 자세가 달라져 접기 자세가 아니면 중단한다. 중간 자세에서는 자동으로 다음 단계에 진입하지 않는다.
- **Reset · 접기**는 설치된 `worker_shutdown` v11의 [양팔·그리퍼 기준 자세 4개](../../VR_teleoperation/package/vr_buttons.py)를 `shutdown1 → shutdown2 → shutdown3 → shutdown4` 순서로 실행하고 양팔을 접은 상태에서 멈춘다. 그리퍼가 열리며 리프트와 머리는 현재 자세를 유지한다. 원본 셸 명령은 호출하지 않으며 `inbound.py`, 토크 및 전원 상태를 바꾸지 않는다. 원본의 진입 단계 선택·한 팔씩 재시도·속도 변경을 사용하지 않는다. 대시보드의 수동 복귀 속도 상한 10°/s를 유지한다. 이미 접은 상태에서는 이동하지 않는다.
- Reset을 열면 제어권을 요청하지 않고 관절값, 단계별 모형과 경로 검사를 표시한다. **실물 접기 시작** 전에는 양팔이 벌어지는 공간 전체와 설치 상태, 빈 그리퍼, 물리 E-stop을 현장에서 확인해야 한다. 충돌 이후 상태가 미확인되었거나 하중이 남아 있다면 복귀 동작을 사용하지 않는다. 확인 뒤에도 새 실측값으로 모든 단계를 검사하고, 한 단계라도 거부되면 첫 단계도 실행하지 않는다.
- [접기와 펼치기 경로 검사](robots/sg2/shutdown/route.py)는 Reset 순서 기준 2·3단계의 바깥쪽 Y와 3·4단계의 책상 뒤쪽 Z에 한해 원래 접기 경로를 따르는 손목을 허용한다. X 제한은 유지한다. 관절 경로를 0.25° 이하 간격으로 검사하고, 단계별 양팔의 이동 공간과 팔·그리퍼·몸체 사이의 충돌을 검사한다. 각 전송 직전에 실제 관절값과 최종 명령을 다시 확인한다. 정책과 일반 Bringup, 펼친 뒤의 마지막 복귀 구간에는 일반 Safety Box와 설정된 작업대 높이를 적용한다. 자동 복귀나 자동 재시도는 없다.
- [책상 보호 구역](robots/sg2/shutdown/clearance.py)은 `sg2_control` 좌표에서 원본 책상 가까운 면 X=75 mm부터 앞쪽 전체를 Z=950 mm까지 채우고 원본의 기둥도 포함한다. 950 mm는 작업용 Z 경계를 활용한 보수적 가정이다. 원본 모델의 상판은 860 mm다. 모형 간 최소 여유는 10 mm다. 설정된 상판 높이나 여유가 이보다 크면 각각 더 큰 값을 책상 검사에 적용한다. 실제 책상이 더 가깝거나 높거나, 설치물·카메라·케이블 등 모델이 반영하지 못하는 돌출물이 경로에 있으면 실행하지 않는다. 실측된 작업대 보정값이나 안전 인증을 제공하는 기능은 아니다.
- 상단의 **실물 정지** 또는 **Esc**로 추론과 동작을 중지할 수 있다. 실행한 탭을 전면에 유지한다. 탭을 숨기면 정지를 요청하며, 실행 화면의 신호가 1.5초 동안 없으면 현재 작업을 취소한다. 연결이 회복되어도 자동 재개하지 않는다. 이 시간은 웹 연결의 만료 기준이며 기계적인 정지 시간이 아니다. **웹 정지는 통신에 의존한다. 물리 E-stop을 별도로 확보한다. 충돌 검사는 실제 책상이나 주변 사람을 감지하지 못한다.**
- 실행 탭이 보이는 상태로 다른 창을 클릭해도 추론 중에는 화면 신호를 보낸다. 다른 창이 활성 상태일 때 이동 계획이 준비되면 제어권을 요청하기 전에 대기한다. 실행한 창으로 돌아와 주변을 확인하고 **실물 실행 계속**을 누른다. 실제 동작과 Bringup 복귀 중에는 활성 상태인 실행 창의 신호만 연결 시간을 연장한다.
- 각 계획에 앞서 시작 자세를 다시 확인하고 기존 `SG2JointCommandClient`로 제어한다. 속도 요청 상한은 15°/s다. 소유권, 피드백, ACK나 카메라 연결을 잃으면 동작을 중단한다. 모델 응답 대기 중에는 제어권을 유지하지 않는다.
- 제어권 요청 전에 로봇 IP에서 오는 명령 채널 구독을 최대 3초간 기다린다. 이때 SG2 명령은 보내지 않는다. 상태 수신이 `ready`여도 구독 확인은 별도로 진행한다. 구독 시간이 초과되면 PC의 `ip route get 192.168.6.2`에서 `src` 뒤의 주소와 로봇의 `inbound.py` 실행 환경 `SG2_ZMQ_SUB_IP`를 대조한다. 주소를 지정하지 않으면 스크립트의 기본값을 사용하므로 재시작할 때도 확인한다. 구독 후에도 0.5초 안에 로봇 측 승인이 없으면 이동하지 않고 브리지 상태와 사유를 표시한다.
- 실기 경로는 모의 피드백과 저장소의 strict gate로 검사했다. 실제 SG2 연결과 현장 동작은 별도 검증이 필요하다.

## 코드 구조와 오프라인 검사

```text
vai_robotics/agentic/
├── __main__.py           CLI와 로컬 서버 시작
├── dashboard/            React·TypeScript 화면 및 HTTP 서버
├── runtime/              세션, 모델 호출, 입력 조합, 녹화
├── research/             연구별 SG2 정책, RoboLab 실행기, 설치와 테스트
│   ├── astranomy/        Direct, Agentic과 변형 설정
│   ├── amp1/             Apple AMP1
│   ├── saycan/           언어와 실행 가능성 점수
│   ├── inner_monologue/  환경 피드백과 계획
│   ├── code_as_policies/ 프로그램과 하위 함수 생성
│   └── interaction/      격리 커널, 모델 요청, 검증된 로봇 인터페이스
├── benchmarks/           Tabletop, RoboLab, CaP-Gym과 RoboDojo 정보
├── simulations/shirt/    MuJoCo 티셔츠 장면, 제어, 렌더링
├── robots/sg2/           SG2 경로 검사, 시뮬레이션과 실물 연결
└── tests/                세션 및 연구 간 비교 테스트
```

[연구 목록](research/catalog.py)에서 프리셋과 실행기를 연결한다. [모델 어댑터](runtime/planners.py)는 프롬프트, 이미지, 중지 신호와 응답 스키마를 받아 계획을 반환한다. [실험 실행기](runtime/experiments.py)가 검증과 녹화를 담당한다.

```bash
python -m unittest discover -b -s vai_robotics/agentic -t . -v
npm --prefix vai_robotics/agentic/dashboard run check
```
