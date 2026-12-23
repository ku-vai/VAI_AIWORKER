# Agentic 대시보드

React와 TypeScript로 작성하고 Vite로 빌드한다. [Python 서버 실행 및 모델 연결](../README.md)을 먼저 확인한다. 개발 환경은 Node.js 22.12 이상과 npm을 권장한다.

## 빌드와 실행

저장소 루트에서 실행한다. `dist/`와 `node_modules/`는 Git에서 제외한다. `npm ci`로 잠금 파일의 의존성을 복원한 뒤 빌드한다.

```bash
cd vai_robotics/agentic/dashboard
npm ci
npm run build
cd ../../..
python -m vai_robotics.agentic
```

[대시보드](http://127.0.0.1:8767/)가 같은 서버의 API와 빌드 결과를 사용한다. 빌드 파일이 없으면 루트 화면에서 빌드 명령을 안내한다. API와 CLI 시뮬레이션은 독립적으로 사용할 수 있다.

## 개발

위 Python 서버를 실행해 두고 별도 터미널에서 다음 명령을 사용한다.

```bash
cd vai_robotics/agentic/dashboard
npm run dev
```

[Vite 화면](http://127.0.0.1:5173/)에서 변경 내용을 바로 확인한다. 기본 API 주소는 `http://127.0.0.1:8767`이다. 서버가 다른 포트를 쓰면 `AGENTIC_API=http://127.0.0.1:8768 npm run dev`처럼 지정한다. Vite는 브라우저의 Host와 Origin을 유지하면서 `/api`, WebSocket과 `/media`를 전달한다. 두 화면은 같은 실험 세션을 조작한다.

|명령|목적|
|---|---|
|`npm run format`|Biome으로 포맷 적용|
|`npm run lint`|Biome 린트 검사|
|`npm test`|Node.js 22.12 이상에서 같은 배치의 결과를 짝짓는 로직과 1,200회 조건 검사|
|`npm run check`|Biome 포맷·린트·import 순서와 TypeScript 검사|
|`npm run build`|타입 검사 후 배포 파일과 의존성 라이선스를 `dist/`에 생성|

## 소스 위치

|경로|역할|
|---|---|
|[src/app](src/app)|탭과 URL, 세션 상태, 실행·정지, 실물 제어 화면 연결, 저장 상태 갱신|
|[src/features/workbench](src/features/workbench)|단일 실행, 세션과 모델 설정, 지시 입력, 실시간 대화|
|[src/features/robolab](src/features/robolab)|DROID 과제 검색과 태그, 지시문, 시드, 관절 입력 선택|
|[src/features/profiles](src/features/profiles)|정책 매개변수와 변경 조건, 기준 복원, 실행 상세|
|[src/features/tabletop](src/features/tabletop)|배치와 과제 선택, 비교 설정 파일 저장 및 복원|
|[src/features/batch](src/features/batch)|비교 실험용 설정·모델 다중 선택, 반복 횟수|
|[src/features/viewport](src/features/viewport)|Three.js 로봇, 관절 보간과 천의 3D 표시|
|[src/features/library](src/features/library)|연구 라이브러리, 원본 벤치마크 스크립트|
|[src/features/gallery](src/features/gallery)|실행 기록, 검색과 선택|
|[src/features/review](src/features/review)|재생, 대화, 턴별 원문·이미지·스키마·실행 결과|
|[src/features/compare](src/features/compare)|통계, 동일 배치별 기준·변경 대조와 동시 재생|
|[src/shared](src/shared), [src/styles](src/styles)|API와 공통 UI, 전역 스타일|
|[server.py](server.py), [joints.py](joints.py)|로컬 HTTP와 읽기 전용 WebSocket|

스타일은 Emotion의 `css` 객체로 각 기능의 `*.styles.ts`에 둔다. 공통 스타일과 테마 변수는 `src/styles/`에서 관리한다. 서버는 문서마다 Emotion용 nonce를 발급한다. JSON 뷰어는 `json-formatter-js`를 npm으로 가져온다. 버전 변경 시 패키지가 삽입하는 스타일의 SHA-256이 [server.py](server.py)의 `JSON_FORMATTER_STYLE_HASH`와 일치하는지 확인한다.

## 실시간 화면과 기록

- `GET /api/tabletop?seed=2`는 배치별 지시를 제공한다. `POST /api/tabletop/plan`은 현재 비교 조건 또는 저장한 그룹을 검증해 JSON으로 돌려준다. 검증 단계에서는 모델이나 로봇을 호출하지 않는다.
- `GET /api/trials?after=...`는 마지막 커서 이후 추가되거나 영상 저장 및 평가가 끝난 기록만 내려준다. 서버가 바뀌면 전체 목록으로 재설정한다. 기존 `GET /api/trials`는 전체 목록을 반환한다.
- `/api/robolab`은 설치된 과제와 지시문만 조회한다. `/api/session`에서 `scene=robolab`과 과제, 시드, 지시문 유형을 선택하고 `/api/run`에서 Isaac Sim을 시작한다. DROID는 좌측·우측·손목 카메라로 표시한다.
- `/api/studies`의 `presets`와 `droid_presets`에서 현재 실행 환경에 해당하는 입력, 한도, 이력 방식을 사용한다. `/api/run`에서 단일 실행은 `preset`으로 한 정책을 지정한다. 비교 실행은 `presets`, `tasks`, `models`, `repeats` 조합을 지정한다.
- `agentic_turns`는 Agentic 계열에만 적용하는 1~1,000 사이 정수다. 티셔츠는 120회, RoboLab은 240회가 기본이다. 한도는 `live.limits`와 저장한 기록에서 확인한다. `persistent` 스위치는 직접 설정의 Codex 시뮬레이션에만 표시한다. 연구 프리셋은 서버가 이력 방식을 결정한다.
- 브라우저는 처음 3D 화면을 열 때 `/api/sg2.bin`을 한 번 받아 메시를 재사용한다. [모델 내보내기](../robots/sg2/web_scene.py)는 MuJoCo의 링크 계층, 관절 축, 그리퍼 연동 계수와 메시를 한 파일에 담는다.
- `/api/joints`는 새 세션마다 `init`에 관절 순서, 티셔츠 면 인덱스와 UV를 담아 전송한다. `pose`는 세션 ID, 순번, 단조 시각, 19개 관절값과 티셔츠의 XYZ를 전달한다. 리프트는 m, 머리 2축과 양팔 각 7축 및 양쪽 그리퍼는 rad다. 실물 피드백이 없거나 오래되면 `q=null`이 된다.
- 서버는 최대 40 Hz로 최신 상태를 확인하고 바뀐 값만 전송한다. 티셔츠 제어는 직접 설정 25 Hz, 연구 설정 15 Hz다. 브라우저는 연속 관측 사이를 보간해 약 60 FPS를 목표로 그린다. 값이나 시점이 바뀌지 않으면 그리기를 멈춘다. 카메라 모드에서만 화면 표시용 JPEG를 요청한다. 모델이 본 이미지는 각 턴의 첨부에 별도로 보관한다.
- `/api/trials/{id}/turns/{number}`는 선택한 턴의 요청과 응답을 불러온다. 응답 대기 중에는 입력부터 확인할 수 있다. `?view=images`는 첨부 목록, `?view=chat`은 첨부와 도구 호출을 제공한다. 대화는 화면 근처의 턴만 읽고 `live.tool_revision`이 변경되면 현재 턴을 갱신한다. 원본 요청의 이미지 순서와 중복을 유지하고, 저장 파일은 내용 해시로 공유한다.
- 제어와 MP4 인코딩은 별도 작업 스레드를 쓴다. 영상 저장이 끝나면 상태의 `media_revision`이 증가하며, 화면에 열린 기록과 영상 링크를 갱신한다.
- 실물 실행은 `/api/run`의 `real_execution: "continuous"`를 확인한다. 이 응답에만 담긴 실행별 토큰으로 실행 탭이 `/api/control`에 연결 신호를 전송한다. 첫 신호를 받아야 실행하며 1.5초 동안 신호가 없으면 중지한다. 같은 대시보드의 다른 탭에서도 현재 실행 그룹에 정지 요청을 보낼 수 있다. 정지 요청은 일반 양식의 요청 잠금과 독립적이다.
