# Apple AMP1

[Apple의 AMP1](https://apple-aiml-research.github.io/ml-amp/)은 모델이 에피소드 동안 유지되는 Python 환경에서 센서 조회, 장면 인식, 동작 검증과 실행을 조합한다.

## 관측 조건 선택

**단일 실행 → 정책 프리셋 → Apple AMP1**에서 **AMP1 관측 조건**을 선택한다. 시뮬레이션에서 **비교 실험 → AMP1 관측 조건 4개 추가**를 누르면 기존에 고른 다른 정책도 유지된다. 네 조건만 비교하려면 다른 정책을 해제한다. 실물에서는 한 번에 한 조건을 실행한다.

|관측 조건|프리셋 ID|추가되는 정보와 도구|RoboLab 하네스|
|---|---|---|---|
|RGB|`amp1-rgb`|선택한 RGB 카메라|`amp1_basic_noperc_rgb_only_nocal`|
|RGB+C|`amp1-calibrated`|카메라 내부 행렬과 로봇 기준 카메라 자세|`amp1_basic_rgb_only`|
|RGB+C+D|`amp1-rgbd`|미터 단위 깊이, 픽셀의 3D 위치와 포인트 클라우드|`amp1_basic_noperc`|
|RGB+C+D+T|`amp1`|물체 분할, 추적, 장면 조회와 편집|`amp1_basic`|

[Apple의 Fig. 5C·5D 실험 정의](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/robolab.md#sensory-ablations-figures-5c-and-5d)에서 T는 물체 인식 도구다. 네 조건 모두 Python과 도구 호출을 사용한다. RGB+C에서는 빈 물체 목록과 포인트 클라우드를 반환한다. RGB와 RGB+C+D에서는 물체 조회와 장면 렌더링을 사용할 수 없다. 관측을 비교할 때는 카메라 목록, 관절·이력 입력, 환경, 모델, 지시, 시드와 호출 한도를 맞춘다. 실물은 각 실행의 시작 자세와 물체 배치도 따로 맞춘다.

## RoboLab에서 한 번 실행하기

[RoboLab 설치](../../benchmarks/robolab/README.md#연구-프리셋-설치)를 마친 뒤 **새 세션 → 실행 환경 → RoboLab**에서 과제를 고른다. 단일 실행에서 위 표의 관측 조건을 선택한다.

[실행기](runner.py)는 `ml-amp d887c5f`의 [프롬프트 구성](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/agents/prompt.py), `amp1` 지침과 SDK, Python 샌드박스를 사용한다. 첫 호출 후 모델이 `ep.observe()`로 지시와 센서 값을 읽고 `show` 또는 `view_image`로 이미지를 요청할 수 있다. `python` 코드, `finish_episode`, `submit_report`를 포함한 도구 호출과 반환값은 세션 대화에 기록한다. `ep.preview`와 `ep.execute`는 Python 코드 안에서 수행되는 SDK 호출이다.

Codex는 한 에피소드 안에서 App Server 대화 하나를 유지한다. 처음에 시스템 지침, 도구 정의와 시작 메시지를 보내고, 실제 도구 결과가 돌아오면 호출 ID를 확인해 해당 요청에 답한다. Code Mode에서는 이미지가 텍스트로 잘리지 않도록 같은 대화에 이미지로 첨부한다. 보고서를 수락하거나 실험을 중지하면 대화를 닫는다. 다음 실험은 새 대화에서 시작한다. Chat Completions 호환 모델에는 Apple 실행기가 구성한 요청을 전달한다.

**모델 응답**은 대시보드가 받은 응답 수이고 **로봇 제어**는 시뮬레이터에서 진행한 제어 스텝 수다. 관측이나 경로 미리보기만으로는 스텝이 늘지 않는다. 도구 실행이 3회 연속 끝나도 제어 스텝이 그대로면 안내가 표시되며 실험은 계속된다. **추론 → 입출력**에서 각 호출의 코드와 반환값을 확인할 수 있다. Codex의 입력 기록에는 해당 호출에서 새로 전달한 내용만 포함된다.

이 경로는 RoboLab `9db0aaf` 위에서 선택한 모델을 한 번 실행한다. 시드나 사용자 지시의 변경 여부, 제공자와 하네스는 `result.json`의 `amp1`에 기록한다. 기본 호출 한도는 600회, 실행 시간 한도는 6시간이다. 모델이 작업을 끝낸 뒤 평가를 위해 정지한 구간은 동작 영상에서 제외한다. 논문의 모델과 반복 조건은 아래 원본 실험 절차에서 확인한다.

RoboLab AMP는 시작할 때 GPU 0의 메모리 사용량이 4 GiB 이상이면 실행을 거부한다. 이때는 모델 호출과 카메라 녹화가 시작되지 않는다. `nvidia-smi`에서 사용량이 4096 MiB 미만으로 내려간 것을 확인한 뒤 다시 실행한다.

## SG2와 Tabletop의 로컬 실행

[실험실](../../README.md)에서 티셔츠, Tabletop 또는 실물 SG2 세션을 만든 뒤 같은 네 조건을 선택한다. [격리 실행 환경 준비](../../benchmarks/tabletop/README.md#환경-준비)가 필요하다. 네 조건 모두 Apple의 Python 3.11 SDK 환경이 필요하다. RoboLab을 설치하지 않아도 저장소 루트에서 아래 명령으로 준비할 수 있다. 설치 시 uv와 bubblewrap이 필요하다.

```bash
python -m vai_robotics.agentic.research.setup --amp1-perception
python -m vai_robotics.agentic.research.setup --amp1-perception --check
```

[정책 모듈](policy.py)이 Apple [원본 템플릿](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/agents/prompts/amp1.md), 조건별 SDK 문서, [첫 메시지](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/agents/loop.py#L246-L252)와 도구를 구성한다. 첫 모델 입력이 이 내용과 일치하는지 확인한다. 원본은 시뮬레이션을 가정한다. 실물 여부는 `ep.observe()["embodiment"]["physical"]`로 확인한다.

티셔츠 SIM과 실물은 같은 [SG2 인터페이스](embodiment.py)를 쓴다. `head`, `wrist_left`, `wrist_right` 카메라 선택과 관절 입력 설정을 따른다. MuJoCo는 가상 카메라와 깊이 버퍼를 사용하고 실물은 센서의 보정값과 영상을 사용한다. 천의 정답 좌표나 파지 판정은 모델에 보내지 않는다. Tabletop은 작업대 위 카메라와 블록 이름 기반 집기 동작을 사용한다.

1. 첫 입력에는 원본 시스템 지침, 도구와 시작 메시지가 들어간다. 작업 지시는 `ep.observe()["instruction"]`으로 확인한다.
2. 에이전트는 `python`으로 같은 커널에서 `ep.observe()`를 호출하거나, `ep.rgb(camera)`로 픽셀을 읽고 `show`로 표시할 이미지를 고른다. `view_image`는 이미 표시한 이미지를 다시 연다. 보정 조건에서 `ep.observe()`는 새 관측을 수집하며 `ep.execute()`는 직전 관측을 무효화한다. `ep.reperceive()`는 현재 관측의 동일한 점군에서 물체를 다시 인식한다. 새 관측 이후에는 물체 번호가 달라질 수 있다.
3. SG2에서는 `ep.ee("left")`, `ep.ee("right")`를 선택하거나 `ep.preview_both`, `ep.execute_both`로 양팔을 함께 제어한다. 목표는 TCP 자세 [x, y, z, qw, qx, qy, qz]와 시간, 그리퍼 닫힘이다. 위치는 m 단위이며 두 환경은 같은 역기구학과 경로 검사를 거친다. 실행 시점의 관측과 제한을 다시 확인한다. 실물은 기존 Safety Box, 현재 자세, 운영자 연결과 중지 검사를 거친다. 카메라를 허용해도 모델 요청에 영상이 들어가는 시점은 에이전트가 선택한다.
4. `finish_episode`로 동작을 끝내고 관찰 근거와 함께 `submit_report`를 호출한다. 보고서와 환경의 성공 판정을 따로 기록한다. Codex는 실험별 대화 하나를 유지하고, Chat Completions는 오래된 이미지가 많아지면 경로를 남겨 재조회할 수 있게 한다.

[SG2 미리보기](preview.py)의 `tcp_fk`는 첫 번째로 요청한 팔의 자세다. `preview_both`의 `arms`에서 각 팔의 자세를 확인할 수 있다. 관절 입력을 허용하면 최상위 `q`는 양팔 14개, 팔별 `q`는 해당 팔의 7개 관절각을 담는다. 경로를 만들지 못하면 `ok=false`, `issues`, `duration=0`과 빈 궤적을 반환한다. 미리보기 통과는 실측 경로의 실행 완료를 보장하지 않는다.

[티셔츠 시뮬레이션](../../simulations/shirt/simulation.py)의 `close_at`은 닫힘이 95%를 넘을 때 손끝 기준점에서 18 mm 이내의 가장 가까운 천 정점을 찾고 그 주변을 연결한다. `actual.held`는 이 연결 상태다. 실물에서는 관절각으로 계산한 그리퍼 간격만으로 천을 잡았는지 판정할 수 없어 `held`를 비워 둔다.

### 로컬 관측 도구

|범위|Python에서 호출하는 예|
|---|---|
|RGB|`show(ep.rgb(cam))`|
|C|`ep.camera(cam).K`, `ep.camera(cam).T_world_cam`, `ep.cameras()`, `ep.annotate(cam, points)`|
|D|`ep.depth(cam)`, `ep.point(cam,u,v)`, `ep.pick(cam,u,v)`, `ep.cloud(stride=2)`|
|T|`ep.objects()`, `ep.object_at_pixel(cam,u,v)`, `ep.object_at(xyz)`, `ep.object_points(obj)`, `ep.segment(cam,u,v)`, `ep.define_object(aabb=box)`, `ep.forget_object(obj)`, `ep.reperceive()`, `show(ep.render())`|

광학 좌표축은 오른쪽·아래·전방 순이다. `T_world_cam`은 카메라 좌표를 SG2 제어 기준 또는 UR5e 월드 기준으로 변환한다. 깊이는 광축 방향 거리(m)이고 0은 결측이다. `ep.point`는 해당 픽셀만 확인해 mm로 반환한다. `ep.pick`은 Apple 서버의 5×5 깊이 조회를 사용한다. 결측 시 [기본 SDK](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/harnesses/_sdk_amp1_basic/robolab_harness/client.py#L607-L636)가 같은 영상에서 4, 8, 16픽셀씩 여덟 방향으로 재시도한다. 성공하면 점을 m로 반환하며 재시도한 경우에는 `offset_px`도 표시한다. `ep.object_at_pixel`도 같은 방식으로 점을 찾는다. 주변까지 깊이가 없으면 조회 오류를 반환한다. `ep.cloud(crop=False)`는 작업 영역 밖의 점도 포함한다.

SG2의 +T 조건에서는 [관측 처리기](sensing/episode.py)가 동기화된 깊이를 받아 [3D 장면](sensing/scene.py)을 만든다. `ep.observe()`에는 분할 결과와 `perception_notes`, 추정 작업면 높이 `table_z_m`이 포함된다. 전체 점 배열을 Python에서 직접 조회한 경우에만 호출 기록에 `ep.cloud`가 남는다. `ep.point`는 개별 위치 조회이고 `ep.render`는 재구성된 장면의 시각화다. [Apple의 +T 작업 지침](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/agents/prompts/amp1.md#how-to-work)은 첫 관측에서 3D 뷰와 물체 목록을 확인하도록 한다.

세션 대화에서 각 도구 호출과 결과를 확인한다. `result.json`의 `amp1.condition`, `amp1.captures`와 `amp1.perception_settings`에 적용한 조건, 관측별 출처와 보정값, 깊이 유효 비율과 인식 파라미터를 기록한다. 캡처 번호는 도구 이벤트의 `capture`에 연결된다. CSV와 비교 표의 `amp1_condition`은 과거 티셔츠 `amp1` 기록을 RGB+C+D로 구분한다. 원본 실험의 카메라와 로봇, 인식 인터페이스 전체, 동작 계획기 및 채점은 RoboLab에서 확인한다.

### 실행 기록 비교

- `amp1.turn1_sha256`은 시스템 지침, 도구, 첫 메시지를 식별한다. 비교 표에서는 이 값, 카메라 목록, 모델, 입력, 한도와 실행 환경 등을 구분한다. 기존 기록의 해시는 소급해 채우지 않는다.
- SG2의 `amp1_timing`과 CSV는 실제 경과 시간 기준이다. `model_median_s`는 호출당 모델 대기 중앙값이다. `capture_s`와 `processing_s`는 보정 관측의 수집 및 처리 합계이며 `warm_capture_median_s`는 첫 수집 이후의 중앙값이다. `preview_s`, `planning_s`, `execution_s`는 미리보기, 실행 전 검사, 장치 실행 시간이다.
- 실물은 실험 동안 읽기 전용 ROS 연결을 유지한다. 새 보정 관측은 요청 시점 이후의 RGB와 동기화된 센서값으로 구성한다. 경로 검사와 운동학 질의는 영상 수신 상태를 검사한 뒤 새 관절 피드백만 읽는다. 모델 대기 중에는 제어권을 유지하지 않는다.

- 같은 관측 조건이라도 카메라 구성은 다를 수 있다. Apple의 [그림 5C와 5D](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/robolab.md#L71-L88)는 전체 카메라와 장면 전용, 손목 전용을 구분한다. 실물 SG2에서 `camera_views`는 모델에 공개한 이름이며 각 턴의 `image_views`는 실제로 표시한 영상이다. 헤드만 선택하면 모델에 손목 카메라 이름도 전달하지 않는다.
- 이전 로컬 실행기는 한 셀에서 메시지를 512개 받으면 실행을 중단했다. 이때 같은 관측의 픽셀 조회와 미리보기도 메시지로 집계됐다. [Apple 커널](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/src/amp/kernel/kernel.py#L224-L291)에서 이 횟수 제한을 확인할 수 없어 제거했다. 오류가 기록된 실행은 실행기 중단 사례로 구분한다.
- 새 로컬 실행은 `local_kernel.sha256`에 `kernel.py`, `cell.py`, `sdk.py`의 바이트를 순서대로 NUL로 구분해 계산한 해시를 기록한다. 이 값은 세 파일만 식별한다. `sensor_requests_per_cell: null`은 센서 조회 횟수 제한이 없다는 뜻이다. CSV에서는 각각 `local_kernel_sha256`, `sensor_requests_per_cell`로 표시하고 이전 기록의 빈칸은 미기록으로 해석한다. 비교 표는 커널 버전과 카메라 구성을 구분한다. 시간, 동작, 모델 호출 한도는 별도다.

### 실물 SG2 센서 확인

[실물 연결](../../README.md#실물-연결)에서 SSH로 기존 ROS 2 카메라에 연결한다. **센서 확인**은 선택한 관측의 수신 여부와 SG2 상태 브리지의 응답을 따로 표시한다. 카메라 설정을 바꾸지 않으며 제어권을 요청하거나 모델을 호출하지 않는다. 실행 시 센서를 다시 확인한다.

- C는 ROS `CameraInfo`의 정류된 투영 행렬과 영상 취득 시각의 `base_link`에서 광학 프레임까지의 TF를 사용한다. 손목 화면의 회전은 보정값과 깊이에도 반영된다.
- D는 정렬된 수치 깊이를 우선한다. 헤드에 깊이가 없으면 정류한 ZED 좌우 영상과 베이스라인에서 좌우 일치 검사를 통과한 SGBM 깊이를 계산해 **스테레오 추정**으로 표시한다. 전체 시차 범위를 탐색할 수 없는 가장자리는 범위를 줄여 추가 매칭하고 같은 좌우 일치 검사를 거친다. 손목은 정렬 깊이 또는 보정값과 TF가 있는 원시 깊이를 사용한다. `16UC1`은 mm, `32FC1`은 m로 읽고 `rgb8` 색상 영상은 거부한다.
- D와 T의 기본은 주 카메라 한 대다. 선택한 모든 카메라에서 보정값과 깊이를 받아야 하며 누락 시 실행을 중단한다. 카메라 간 최대 시각 차이는 100 ms, RGB와 깊이는 35 ms, 스테레오 쌍은 1 ms다.
- T는 실측 관절로 로봇 팔을 제외한 뒤 작업면을 추정한다. 헤드 스테레오는 1 m에서 반 픽셀의 시차 오차가 약 22 mm에 해당해 인식에만 잡음 필터와 별도 거리 기준을 적용한다. 물체 수와 높이는 추정치다. 인식으로 Safety Box나 경로 검사를 변경하지 않는다.

#### D405 손목 카메라의 RGB와 깊이 동시 수신

손목의 `color/image_rect_raw`에서 `rgb8`을 받는 것은 정상이다. `depth/image_rect_raw`도 `rgb8`이면 [RealSense의 colorizer 필터](https://github.com/realsenseai/realsense-ros#post-processing-filters)를 확인한다. 필터를 끄면 일반 컬러 영상이 유지되고 깊이 토픽에 픽셀별 거리값이 나온다. 실험 중에는 변경하지 않는다. 같은 토픽을 구독 중인 프로그램에도 적용된다.

현재 SG2의 AI Worker 컨테이너에서 카메라와 같은 ROS 환경으로 아래 명령을 실행하면 양쪽 손목의 깊이 시각화만 꺼진다. `enable_color`와 `enable_depth`가 모두 켜져 있어야 한다.

```bash
ros2 param set /camera_left/camera_left colorizer.enable false
ros2 param set /camera_right/camera_right colorizer.enable false
```

위 명령은 현재 카메라 노드에만 적용된다. 이 SG2의 `ffw_bringup/launch/ffw_sg2_teleop.launch.py`에는 다음 기동에도 두 손목이 수치 깊이를 보내도록 `colorizer.enable1`과 `colorizer.enable2`의 기본값을 `false`로 지정했다. 다른 시작 파일이나 설치에서는 기본값이 다를 수 있다. 현재 노드에서 깊이 색상화를 다시 켜려면 위 명령에서 `false`를 `true`로 바꾼다.

대시보드의 **센서 확인**은 설정을 변경하지 않는다. 두 손목을 선택한 RGB+C+D 또는 RGB+C+D+T에서 각 손목의 `ROS 16UC1`과 유효 깊이 비율을 확인한다. 모델은 같은 관측에서 `ep.rgb("wrist_left")`와 `ep.depth("wrist_left")`로 RGB와 정렬된 미터 단위 깊이를 각각 읽을 수 있다.

## 원본 실험 준비와 첫 실행

1. [설치 안내](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/quickstart.md)에 따라 Linux NVIDIA GPU 환경에 `ml-amp`와 원하는 벤치마크를 준비한다. 기준 커밋은 `d887c5f2accb258a633cd6d3db308adc677a7a27`이다. RoboLab은 `external/robolab`에 v0.3.1, 데이터, 전용 Isaac Sim 5.0 환경을 설치한다. [벤치마크별 버전과 시드](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/reproducibility.md)를 확인한다.
2. 해당 셸에 Opus용 `ANTHROPIC_API_KEY` 또는 Gemini용 `GEMINI_API_KEY`를 설정한다. `ml-amp` 루트에서 `uv run --frozen amp doctor --skip model-call`로 모델 호출 없이 환경을 확인할 수 있다.
3. 대시보드에서 Apple 원본 프리셋과 과제를 선택하고 스크립트를 저장한다. `ml-amp` 루트에서 `bash <저장한 파일 경로>`로 실행한다. 저장만 하면 API 호출이 없다. 실제 실행 시에는 모델 생성 코드가 Apple의 샌드박스에서 실행되며 API 사용료가 발생할 수 있다.

저장소 루트의 CLI에서도 스크립트를 만들 수 있다. 첫 명령은 바나나를 그릇에 넣는 과제를 한 번만 시험하도록 설정한다. 두 번째 명령은 전체 벤치마크에서 Basic과 Assistive를 비교하는 스크립트를 만든다.

```bash
python -m vai_robotics.agentic.research.amp1.native --preset amp1-basic --task BananaInBowlTask --runs 1 > amp1-one.sh
python -m vai_robotics.agentic.research.amp1.native --preset amp1-assistive --task full120 > amp1-pair.sh
```

`--run`에 준비한 `ml-amp`의 위치를 지정하면 스크립트를 출력하는 단계를 생략하고 바로 실행한다.

```bash
python -m vai_robotics.agentic.research.amp1.native --preset amp1-basic --task BananaInBowlTask --runs 1 --run ../AMP
```

## 프리셋과 비교 단위

|프리셋|조건|
|---|---|
|`amp1-basic`, `amp1-gemini`, `amp1-low`|기본은 Opus 5.5 high. 각각 기본, Gemini 4 Argon high, Opus 5.5 low|
|`amp1-vague`, `amp1-specific`|모호한 지시 또는 구체적인 지시|
|`amp1-assistive`|과제마다 Basic과 Assistive를 함께 실행|
|`amp1-rgbd`, `amp1-calibrated`, `amp1-rgb`, `amp1-text`|인식 도구 제외, 깊이 제외, RGB만, 카메라 설명 텍스트만. 텍스트 조건은 별도 시각 모델 호출 사용|
|`amp1-sensors`, `amp1-scene`, `amp1-wrist`|전체·고정·손목 카메라 각각에 대해 기본과 앞의 세 이미지 조건을 한 번에 비교|
|`amp1-libero`, `amp1-robosuite`, `amp1-behavior`|[CaP-Gym](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/capgym.md) 전체 평가. 각각 3,000회, 700회, 50회|
|`amp1-robodojo`|[RoboDojo](https://github.com/apple-aiml-research/ml-amp/blob/d887c5f2accb258a633cd6d3db308adc677a7a27/docs/robodojo.md) 시드 2에서 사전 연습 없이 2,100회|

RoboLab은 과제와 조건마다 기본 10회씩 실행한다. `full120`은 조건당 1,200회이며 `amp1-assistive`는 2,400회가 된다. `ablation30`은 NVIDIA의 비교 과제 30개에 Apple 설정을 적용하는 추가 선택지다. CaP-Gym과 RoboDojo는 과제와 반복 횟수가 정해져 있으므로 `--task`, `--runs`를 생략한다.

Apple은 환경을 만들 때마다 시드를 0으로 정한다. [NVIDIA Astranomy](https://research.nvidia.com/labs/srl/projects/astranomy/)의 공개 코드용 프리셋은 다른 RoboLab 커밋에서 시드 0~4를 별도 실행한다. 과제명이 같아도 초기 상태와 반복 횟수가 달라서 에피소드별 일대일 비교에는 적합하지 않다.

결과는 `ml-amp/runs/agentic/` 아래에 쌓인다. 같은 명령을 다시 실행하면 중단된 실험을 이어간다. RoboLab은 각 출력 폴더에서 `robolab/merged/<run_id>/results.json`, CaP-Gym과 RoboDojo는 `summary.json`을 확인한다. 원본 결과는 SG2 갤러리와 별도로 보관된다.
