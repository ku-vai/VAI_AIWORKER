# SayCan

[프로젝트](https://say-can.github.io/)와 [Google Robot Pick & Place 노트북](https://github.com/google-research/google-research/blob/master/saycan/SayCan-Robot-Pick-Place.ipynb)의 탁상 실험을 기준으로 삼았다. [Tabletop 실행 안내](../../benchmarks/tabletop/README.md)를 따라 `saycan-demo` 시드 2를 선택한다.

- 원본 데모의 물체와 장소 조합 52개, 종료 후보 1개를 만든다. 언어 점수와 실행 가능성을 곱하고 가장 높은 후보를 고른다. 종료 후보의 실행 가능성은 0.2다. 최대 5회 선택한 뒤 계획한 순서로 실행한다.
- `scoring=logprobs`는 호환 API에 각 후보를 붙인 텍스트를 보낸다. `echo=true`, `max_tokens=0`, `temperature=0`, `logprobs=1`로 받은 후보 토큰의 로그 확률 합을 사용한다. 지원하지 않는 API는 오류를 표시한다. `auto`에서는 원본 `text-davinci-002` API에 이 방식을 적용하고, Codex 등은 `rank`로 모델이 각 후보에 부여한 점수를 쓴다. 기록의 `configuration.scoring`에서 구분한다.
- 공식 설정의 ViLD 체크포인트에 익명 다운로드 권한이 없어 물체 인식은 시뮬레이터 목록으로 대체했다. `describe_objects`를 켜면 이 목록을 언어 모델에도 제공한다. 원본 예시의 기본값은 꺼짐이다. 다른 Tabletop 과제에서는 추가 색상과 장소 후보를 확장한다.
- `skill=transporter`는 [공개 ckpt_40000과 CLIP ViT-B/32](../../benchmarks/tabletop/weights.py)를 사용한다. RGB-D 투영, 물체 집기와 놓기 히트맵, 선택한 픽셀을 [로컬 추론 코드](../../benchmarks/tabletop/transporter.py)로 계산한다. `skill=poses`에서는 시뮬레이터 좌표로 대체해 하위 정책의 영향을 분리한다.
- `fusion`, `affordance_weight`, `done_prior`, `plan_first`, `max_decisions`로 결합 방식과 실행 순서를 바꾼다. SG2와 DROID는 현장 관측으로 후보 동작과 실행 가능성을 모델이 제안한다. 경로 검사에 실패한 후보의 실행 가능성은 0이다. 실제 실행 직전에도 해당 로봇의 검사를 거친다.
