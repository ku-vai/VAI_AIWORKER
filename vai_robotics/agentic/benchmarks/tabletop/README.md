# Tabletop · 배치를 통제한 조작 실험

[연구 라이브러리](http://127.0.0.1:8767/#library)에서 **Tabletop 기준 과제 열기**를 누르면 해당 연구의 과제, 시드와 정책을 적용한 SIM 세션이 열린다. 이 단계에서는 모델을 호출하지 않는다. **새 세션 → Tabletop**에서 같은 과제에 다른 정책을 선택해도 된다.

|연구|출발점|조정할 수 있는 조건|
|---|---|---|
|[SayCan](../../research/saycan/README.md)|`saycan-demo`, 공개 노트북의 시드 2. 블록 4개를 서로 다른 모서리에 놓기|언어 점수, 실행 가능성, 종료 후보, 계획과 실행 순서, 집기 모델|
|[Inner Monologue](../../research/inner_monologue/README.md)|`matching`, 로컬 시드 0. 같은 색 그릇 찾기|물체 목록, 성공 여부, 달성 목표, 시각·동작 잡음, 최대 단계|
|[Code as Policies](../../research/code_as_policies/README.md)|`cap-demo`, 로컬 시드 18. 파란 블록을 노란 그릇에 놓기|하위 함수 생성, 재귀 깊이, 예시, 오류 수정, 생성 API|

**기준 설정**은 공개 실험의 절차를 이 실행기에 맞춘 시작점이다. 원문의 대규모 실물 평가나 과거 모델의 점수로 해석할 수 없다. 정책별 **원본과의 차이**에서 대체한 구성 요소를 확인한다. 모든 실행에 실제 모델 이름, 과제 버전과 시드가 남는다. 세 연구의 `configuration`에는 원본 모델, 출처 버전, 전체 설정, 변경값과 조건 ID가 기록되며 `paper_replication`은 `false`다. 같은 물리 배치에서도 모델 응답과 물리 결과가 달라질 수 있다.

## 실험하기

1. **단일 실행**에서 모델을 고르고 기준 설정으로 한 번 실행한다. 과제 지시를 바꿀 수 있다. 직접 입력한 지시는 자동 평가를 생략하므로 영상과 수동 평가로 확인한다.
2. **설정 편집**에서 한 항목을 바꾼 후 **설정 적용 → 기준과 1:1 비교**를 선택한다. **내 설정 저장 · 불러오기**는 이 브라우저의 같은 정책과 환경에서 다시 쓸 수 있다. **기준 복원**은 편집값을 지운다.
3. **비교 실험**에서 과제·조건·모델을 추가한다. 서로 다른 초기 배치 수를 3으로 정하면 시작 시드부터 연속 3개를 사용한다. 각 시드의 초기 물체와 지시는 모든 조건에 공통으로 적용된다. 반복 횟수는 동일 배치를 다시 실행하는 횟수다. **복제 후 수정**은 변경한 조건을 그대로 복사해 한 항목 더 조정할 때 쓴다. **비교 실행**에 표시되는 총횟수를 확인한다.
4. **결과 비교**에서 자동 판정의 성공 수와 판정 수, 호출 수, 언어 모델 대기, 집기 예측 시간과 동작 시간을 확인한다. **기준과 변경 결과**는 같은 묶음의 과제, 버전, 지시, 모델, 시드, 반복 번호가 일치하는 실행만 짝짓는다. **결과가 다른 쌍만**을 고르면 기준과 변경 중 한쪽만 성공한 영상을 한 쌍씩 동시 재생할 수 있다. 판정이 빠진 쌍은 미판정에 포함한다. **상세**에서 프롬프트, 응답, 도구 호출과 실제 로봇 실행을 대조한다. 집기 히트맵은 시각 정책의 진단 자료라서 언어 모델이 받은 이미지 목록과 분리된다.
5. **비교 설정 저장**으로 JSON을 내보내거나 **같은 설정으로 비교 열기**로 새 SIM 세션에 복원한다. 매개변수, 모델, 과제, 배치, 반복, 순서와 실제 점수 방식이 검증된다. 파일을 불러온 뒤 설정을 바꾸고 별도 파일로 저장할 수 있다. 파일에 인증 정보와 카메라 영상은 저장하지 않는다. 지시문은 포함된다.

## 바로 불러올 수 있는 실험

Tabletop 세션에서 **비교 실험 → 파일 불러오기**를 누르고 아래 JSON을 선택한다. 세 파일은 모델이 `gpt-6.3-astra`로 설정되어 있다. 파일을 불러오면 구성을 확인하고 편집할 수 있다. **비교 실행**을 눌러야 모델을 호출한다.

|비교 설정|실행 수|고정한 조건과 살펴볼 차이|
|---|---:|---|
|[SayCan 집기 방식 비교](plans/saycan-skill-pair.json)|2|시드 18에서 파란 블록을 노란 그릇에 놓는다. 하위 집기에 RGB-D 예측을 쓸 때와 시뮬레이터 좌표를 쓸 때를 비교한다.|
|[같은 장면에서 5개 조건](plans/five-conditions.json)|5|같은 과제와 시드로 SayCan, Inner Monologue 두 피드백 방식, Code as Policies, AMP1 RGB를 실행한다.|
|[Inner Monologue 표 1의 언어 모델 조건](plans/inner-monologue-table1.json)|1,200|8개 과제 × 3개 피드백 조건 × 시드 0~49. 모델 사용량이 크므로 작은 실험은 배치 수와 과제 수를 줄인다.|

이 PC의 **실행 기록 → SIM 검증 예시** 필터에서 첫 두 비교의 실제 수행 기록을 볼 수 있다. `results.csv`의 `example` 열로도 구분된다. 시드 18의 SayCan 두 실행은 모델이 같은 동작을 골랐지만 하위 모델의 놓기 예측에 따라 결과가 갈렸다. 이 한 쌍으로 정책의 평균 성능을 판단할 수 없다. 세 번째 파일은 구성만 검증했다.

설정 파일의 `resolved`는 실행 시 적용할 전체 값과 버전을 검증하기 위한 스냅샷이다. 실험을 바꾸려면 원본을 보관하고 대시보드에서 수정한 뒤 새 파일로 저장한다. 직접 편집할 때는 **사본**에서 `resolved`와 `total`을 지우고 `variants`의 `settings`, 모델이나 배치 수를 수정한다. 과제나 시작 시드를 바꾸면서 새 기본 지시를 쓰려면 `instruction`도 지운다. 이후 `--plan`으로 검증하거나 대시보드로 불러온다.

## 환경 준비

저장소 루트에서 [Agentic 설치](../../README.md#시작하기)를 마친 Python 3.12 환경을 사용한다. 아래 예시는 Ubuntu다. 시스템 Python에는 격리된 모델 코드 실행에 필요한 패키지를 준비한다. Ubuntu 패키지 이름은 `bubblewrap libseccomp2 python3-numpy python3-pil python3-shapely poppler-utils`다. PyBullet 휠이 없는 플랫폼에서는 C++ 컴파일러도 필요하다.

```bash
python -m pip install -r vai_robotics/agentic/benchmarks/tabletop/requirements.txt
python -m vai_robotics.agentic.benchmarks.tabletop.setup --weights --kernel
python -m vai_robotics.agentic.benchmarks.tabletop.setup --check --weights --kernel
```

- 첫 설치는 UR5e, Robotiq 2F-85, 그릇, 공개 노트북 두 개, 논문 PDF, 시각 정책과 CLIP 가중치를 내려받는다. [자산](setup.py), [프롬프트 출처](prompts.py), [가중치](weights.py)의 고정 해시를 검증한다. 실행 중 원본 노트북을 실행하지 않는다. `--check`는 로컬 파일만 검사한다.
- 설치 파일은 저장소의 `.cache/agentic/research/tabletop/`에 보관한다. 이미 받은 Hugging Face의 CLIP 파일은 일치하는 버전만 재사용한다. `AGENTIC_TABLE_DEVICE=cpu`로 시각 정책을 CPU에서 실행할 수 있다. 기본값은 CUDA가 있으면 CUDA다.
- Code as Policies와 로컬 AMP1은 `/usr/bin/python3`와 Linux 사용자 네임스페이스가 필요하다. 격리 실행을 시작할 수 없으면 해당 실행은 중단된다. 시스템에 Shapely가 없다면 해당 Python 버전의 Shapely를 캐시의 `kernel-py38` 같은 경로에 설치할 수 있다. 이 PC에서는 Python 3.8용 Shapely 1.8.5.post1을 사용했다.
- Tabletop은 PyBullet DIRECT에서 물리 스텝을 초당 480회 진행한다. 12 FPS로 녹화한다. 그리퍼의 물리 접촉으로 물체가 이동한다. 작업을 마쳤을 때 평가기가 물체 위치를 읽는다. 정책은 평가 결과를 입력으로 받지 않는다.

## 명령행에서 재실행하기

설정 검증만 할 때는 `--plan`만 사용한다. SIM을 시작하는 명령에는 `--run-task`를 붙인다. 대시보드에서 저장한 파일의 모델이 현재 서버에 등록되어 있어야 한다. API 모델은 `--api-base`와 `--api-model`을 함께 전달한다.

```bash
python -m vai_robotics.agentic --plan vai_robotics/agentic/benchmarks/tabletop/plans/saycan-skill-pair.json
python -m vai_robotics.agentic --plan vai_robotics/agentic/benchmarks/tabletop/plans/saycan-skill-pair.json --run-task
```

다음 예시는 모델을 호출한다. 첫 명령은 기준 과제 한 개를 실행한다. 두 번째 명령은 같은 과제에서 집기 모델만 바꾼다. 세 번째 명령은 물체 정보와 피드백 조건을 두 배치에 걸쳐 비교한다.

```bash
python -m vai_robotics.agentic --scene tabletop --task saycan-demo --seed 2 --preset saycan --run-task

python -m vai_robotics.agentic --scene tabletop --task cap-demo --seed 18 --run-task \
  --condition '{"preset":"saycan"}' \
  --condition '{"preset":"saycan","settings":{"skill":"poses"}}'

python -m vai_robotics.agentic --scene tabletop --task matching --seed-count 2 --run-task \
  --condition '{"preset":"inner-monologue","settings":{"feedback":"objects"}}' \
  --condition '{"preset":"inner-monologue","settings":{"feedback":"success"}}' \
  --condition '{"preset":"inner-monologue"}'
```

## 비교할 때 확인할 사항

- `cap-demo`와 `saycan-demo`는 각 공개 노트북의 장면 생성 순서와 물체 사이 15cm 간격을 적용한다. CaP는 특정 초기 시드를 지정하지 않아 예시 색상이 함께 뽑히는 첫 시드 18을 기준으로 골랐다. 다른 시드에서는 실제 물체에 맞춰 지시의 색을 바꾼다.
- Inner Monologue의 8개 과제 계열은 `pick-place`, `stack`, `all-at`, `all-in`, `corners`, `matching`, `mismatched`, `stack-at`이다. 10가지 색상, 최대 블록 4개와 그릇 3개, 기준 위치 9개를 사용한다. 원본의 모든 배치와 평가 코드가 공개된 것은 아니므로 샘플링과 [성공 판정](catalog.py)은 로컬 구현이다.
- 물체·위치 도달은 XY 거리 4cm 미만을 요구한다. 물체 위에 놓을 때는 높이도 비교한다. 서로 다른 모서리에는 서로 다른 블록이 있어야 한다. 쌓기는 연속된 블록 사이 수평 거리 2.8cm 미만과 높이 차이 3~5.5cm도 검사한다. 피드백 반경을 바꿔도 평가기는 그대로 유지한다.
- 기준 정책 간에는 하위 제어와 관측 수준이 다르다. 언어 계획만 비교하려면 SayCan과 Inner Monologue에서 집기 정책을 `poses`로 맞추고, 위치 잡음을 0으로 조정한 뒤 세 정책의 집기 동작 제어를 동일하게 설정한다. 조건 파일과 원본 대비 변경 내역을 함께 보관한다.
- `results.csv`에 `condition_id`, `parameters`, `changes`, `scoring`, `seed_start`, `seed_count`, `skill_s`가 포함된다. 시드별 과제 판정은 `benchmark_success`다. 기록 폴더에서 `result.json`, `motion.mp4`, `full.mp4`, `transport-*.png`를 확인할 수 있다.
