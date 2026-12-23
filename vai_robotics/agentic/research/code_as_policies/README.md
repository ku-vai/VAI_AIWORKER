# Code as Policies

[프로젝트](https://code-as-policies.github.io/)와 [Google Interactive Demo](https://github.com/google-research/google-research/blob/master/code_as_policies/Interactive_Demo.ipynb)를 참고했다. [Tabletop](../../benchmarks/tabletop/README.md)에서 `cap-demo`와 시드 18을 선택하면 공개 예시의 명령을 시험할 수 있다.

- 물체 이름으로 시작해 프로그램을 작성한다. 필요한 경우 모델이 물체, 위치, 질의, 도형 변환을 위한 하위 프로그램을 생성한다. 정의되지 않은 호출은 함수 정의를 생성해 연결한다. [API](table.py) 요청, 인수와 실행 결과가 각 턴에 남는다.
- 공개 데모의 6개 프롬프트를 고정 버전 노트북에서 읽는다. `generation=completion`은 호환 API에서 온도 0, 최대 512토큰과 모듈별 종료 문자열을 쓴다. Codex에서는 `structured`로 Python 코드 필드를 반환한다. 과거의 `code-davinci-002` 실행 결과를 재사용하지 않는다.
- `hierarchical`로 새 함수 생성을 끄고 켠다. `helper_depth`와 `max_calls`는 호출 깊이 및 총 생성 횟수, `repairs`는 오류 뒤 수정 기회다. 기본값에서는 수정 요청이 없다. 한 실험 안에서 커널을 유지하고 다음 실험은 새 커널로 시작한다.
- Tabletop의 물체 좌표는 노트북처럼 시뮬레이터에서 읽는다. SG2와 DROID는 로봇별 관측, 경로 미리보기와 실행 API를 제공한다. 모델이 작성한 Python은 [격리된 프로세스](../interaction/kernel.py)에서 실행되고 제어 요청은 호스트의 검사 경로를 거친다.
