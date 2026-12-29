# UR5e teleoperation

Quest 3의 컨트롤러 한 개 또는 3Dconnexion SpaceMouse로 TCP의 3축 이동과 3축 회전을 조작한다. MuJoCo는 DRY RUN, SIM RUN, REAL RUN에서 UR5e 손목에 장착된 OnRobot RG2와 두 손가락을 표시한다. 시뮬레이션의 팔 제어 기준은 손목 플랜지(`attachment_site`), 실기의 기준은 티치 펜던트에 설정된 TCP다. 두 환경에서 같은 지점을 비교하려면 툴 오프셋을 맞춘다.

## 설치

[기존 Python 환경](../../SETUP.md)을 활성화하고 저장소 루트에서 실행한다. **Quest + 시뮬레이션**은 이 환경만으로 실행할 수 있다. SpaceMouse에는 `pyspacemouse`와 시스템 HIDAPI, 실물 UR5e와 RG2에는 각각 `ur-rtde`와 `pymodbus`를 사용한다. Python 패키지는 다음 명령으로 설치한다.

```bash
python -m pip install -r vai_robotics/requirements-teleop.txt
```

- **macOS**에서는 `brew install hidapi cmake boost`로 네이티브 의존성을 설치한다. Apple Silicon에서 Xcode Command Line Tools와 CMake 4를 사용해 검증한 명령은 `CMAKE_POLICY_VERSION_MINIMUM=3.5 python -m pip install -r vai_robotics/requirements-teleop.txt`다.
- **Ubuntu**에서는 HIDAPI 개발 패키지(`libhidapi-dev`)와 SpaceMouse의 hidraw 장치 접근 권한이 필요하다. 연결된 장치를 다른 드라이버가 독점하고 있으면 해당 드라이버를 종료한다. [PySpaceMouse 설치 안내](https://github.com/JakubAndrysek/PySpaceMouse)

## 실행

노트북은 [시뮬레이션](notebooks/sim_teleop.ipynb)과 [실기](notebooks/real_teleop.ipynb) 중 하나를 선택한다. 터미널에서는 아래 네 조합 중 하나를 실행한다. `QUEST_HOST`는 헤드셋에서 접속할 **PC의 LAN 주소**, `ROBOT_IP`는 **UR 컨트롤러 주소**로 설정한다.

```bash
python -m vai_robotics.ur5e.teleop --backend sim  --input quest --quest-host "$QUEST_HOST"
python -m vai_robotics.ur5e.teleop --backend sim  --input spacemouse
python -m vai_robotics.ur5e.teleop --backend real --input quest --quest-host "$QUEST_HOST" --robot-ip "$ROBOT_IP"
python -m vai_robotics.ur5e.teleop --backend real --input spacemouse --robot-ip "$ROBOT_IP"
```

### Quest 작업자 보정

1. 시뮬레이션 또는 실기 노트북에서 `DEVICE = 'quest'`와 `QUEST_HOST`를 설정한다. **Quest 작업자 보정** 셀에서 `CALIBRATE_QUEST = True`, `QUEST_PROFILE = None`으로 실행하면 UR5e에 연결하기 전에 AI Worker 수집 창이 열린다. CLI에서는 Quest 실행 명령에 `--calibrate-quest`를 추가한다.
2. Quest Browser에서 표시된 주소를 열고 XR을 시작한다. 로봇을 바라보고 양손 컨트롤러의 grip을 놓는다. **전진·왼쪽·상승·오른쪽** 각 방향으로 양손을 함께 움직였다가 돌아온다. 방향마다 **선택 동작 5회 수집**을 누른다. 회차마다 3초 준비하고 6초간 기록한다. [AI Worker 수집 안내](../../VR_teleoperation/docs/CALIBRATION.md)
3. 이름을 입력하고 **저장·보정 계산 후 종료**를 누른다. 20회 수집과 행렬 계산을 마치면 텔레옵이 열리고 선택한 `HAND`의 위치 보정이 적용된다. 패널의 **앞뒤·좌우 반전 (180°)**은 보정된 이동 방향에 적용한다. 손목 회전은 기존 회전 매핑을 사용한다.

다음 실행에서는 `CALIBRATE_QUEST = False`로 두고 **Input Device → 작업자 보정**에서 저장한 파일명을 선택한다. 목록에는 AI Worker와 공유하는 `VR_teleoperation/calibration/profiles/`와 `calibration/diagnostics/`의 프로필이 표시된다. 시작부터 같은 프로필을 쓰려면 `QUEST_PROFILE` 또는 CLI의 `--quest-profile`에 해당 JSON 경로를 지정한다. 기본값은 **보정 미적용**이다.

DRY RUN 대기 중에는 헤드셋 연결 전에도 선택할 수 있다. SIM RUN과 REAL RUN에서는 선택한 손이 추적되고 grip과 트리거를 놓은 상태에서 변경한다. 녹화·복귀 중에는 보정을 고정한다. 패널에 적용 중인 파일명과 ID가 표시되면 grip을 놓았다 다시 잡아 조작한다.

### 조작 패널

SIM·REAL teleop 노트북에서 `WEB_DASHBOARD = True`로 마지막 셀을 실행하면 셀 출력에 UR5e·RG2의 3D 장면과 상태 패널이 함께 열린다. **새 탭에서 대시보드 열기**를 누르면 같은 세션을 큰 화면으로 볼 수 있다. 원격 커널을 SSH로 쓰는 경우에는 출력된 `127.0.0.1` 포트를 로컬의 같은 포트로 포워딩한다.

브라우저는 접속할 때 3D 모델을 한 번 받고, 움직이는 동안 WebSocket으로 관절각 6개와 그리퍼 폭을 최대 50 Hz로 받는다. 브라우저는 표시용으로 약 35 ms 분량의 샘플을 모아 화면 주사율에 맞춰 보간한다. 새 샘플이 늦어지면 마지막 자세에서 멈추고, 1.5초 동안 수신이 끊기면 모델을 숨긴다. 상태 표와 그래프는 약 10 Hz로 갱신된다.

웹 패널에서 TCP·관절 실측값과 목표값, Clutch, 녹화 상태를 확인한다. DRY RUN은 MuJoCo 미리보기 자세를, REAL RUN은 로봇에서 읽은 관절 자세를 표시한다. 실기 조작과 녹화에는 데스크톱 패널을 사용한다. 입력 장치 없이 시뮬레이션을 움직이려면 SIM 노트북에서 `DEVICE = 'sliders'`를 선택하고 웹 패널의 J1–J6 목표 각도를 바꾼다. 셀을 중단하면 해당 웹 세션도 종료된다.

기존 노트북 환경에는 저장소 루트에서 `python -m pip install -r vai_robotics/requirements-dashboard.txt`로 웹 의존성을 추가한다.

CLI에서는 teleop 명령에 `--web-dashboard`를 추가한다. 노트북의 `WEB_DASHBOARD = False`는 웹 화면을 끈다. 로봇이나 입력 장치 없이 화면을 확인하려면 저장소 루트에서 `python -m vai_robotics.ur5e.web_dashboard`를 실행한다. 이 데모는 번들 MuJoCo 모델을 움직이며, Ctrl+C로 종료한다.

데스크톱에서 teleop을 실행하면 설정 패널이 함께 열린다. 상단에는 Clutch와 제어 루프의 현재 상태가 표시된다. **조작 준비 완료**에서 Clutch를 누르면 현재 실행 모드에 따라 **미리보기 조작 중**, **시뮬레이션 조작 중**, **실기 조작 중**으로 바뀐다. 상태 데이터가 끊기면 **상태 수신 대기**가 표시된다.

조작 중 **Clutch를 놓으세요**가 뜨면 **Input Device → Last Hold**에서 직전 조작이 끝난 이유를 확인한다. `Holding` 이후에도 teleop 루프는 입력과 feedback을 계속 확인한다. 터미널이 시작 시 출력하는 `logs/ur5e/teleop-*.log`에 세션별 전환 시각, 실행 모드, Command Mode, Control Law와 마지막으로 확인한 HID 버튼 상태가 남는다. Episode Record를 켤 필요는 없다.

| 로그 예시 | 의미 |
| --- | --- |
| `SpaceMouse HID reported button 1 released` | 장치에서 1번 버튼이 누름에서 놓음으로 바뀐 보고를 받았다. 한 번의 poll 안에서 다시 눌리면 `already pressed again`도 남는다. |
| `Control loop interval 130.0 ms (allowed 0–120 ms)` · `last HID button 1=pressed` | 마지막으로 확인한 버튼은 눌려 있었다. 두 제어 주기 사이의 시간이 120 ms를 넘어 현재 target을 해제했다. |
| `SpaceMouse nonzero motion report is 180 ms old (limit 150 ms)` | 캡이 움직인다고 보고된 뒤 150 ms 넘게 축 값이 갱신되지 않아 해당 입력을 폐기했다. |
| `UR5e feedback is stale` | RTDE timestamp가 갱신되지 않았다. 기록된 경과 시간과 REAL RUN에서 DRY RUN으로 전환됐는지 확인할 수 있다. |
| `Clutch release required` | 새 조작을 시작하기 전에 버튼 해제가 필요해졌다. 이미 진행 중이던 조작이 끝나면서 같은 안내가 뜨면 해당 `Holding` 이벤트에 `panel=release-clutch`가 붙는다. |
| `Session ended` | teleop 루프 자체가 끝났다. 뒤에 패널·뷰어 종료, 인터럽트 또는 예외가 기록된다. |

**DRY RUN**에서 Clutch를 누른 채 조작하면 MuJoCo의 가상 팔만 움직인다. Clutch를 놓으면 가상 팔이 기준 자세로 돌아간다. 기준은 시뮬레이션에서는 SIM RUN에 보존된 현재 관절 자세이고, 실기에서는 UR에서 읽은 현재 관절 자세다. 다음에 Clutch를 누르면 그 자세에서 새 미리보기를 시작한다. 패널의 **Measured**와 **Target**에서 TCP 위치(mm)와 rotation vector(°)를 비교할 수 있다.

**Input Device → Input Scale**에서 Delta 모드의 Quest·SpaceMouse 이동 및 회전 배율을 10~200%로 조절한다. 기본값은 100%다. 예를 들어 TCP Delta에서 200%로 설정하면 천천히 움직인 손의 1 cm 이동이 2 cm의 TCP 목표 이동에 해당한다. 각 제어 주기의 명령에는 속도 제한이 적용된다.

- **시뮬레이션**은 **SIM RUN**으로 시작한다. 처음부터 미리보기를 열려면 `python -m vai_robotics.ur5e.teleop --backend sim --input spacemouse --dry-run`을 실행한다. 노트북에서는 `START_IN_DRY_RUN = True`로 설정한다. 실행 중에는 패널에서 모드를 바꿀 수 있다.
- **실기**는 수신 전용 **DRY RUN**으로 시작한다. **REAL RUN · 실기 구동**을 누르면 실기 제어에 연결한다. Quest는 grip 상태나 추적 여부와 관계없이 전환할 수 있다. 전환 후 선택한 손의 grip이 놓인 상태로 추적되면 **조작 준비 완료**가 표시된다. 그때 grip을 누른 채 움직이면 팔이 따라가고, 놓으면 정지한다. 같은 MuJoCo 창에서 가상 팔이 Clutch 상태와 관계없이 UR에서 수신한 6개 관절각을 따라 움직인다. 패널에서 실측 TCP와 명령 목표를 비교할 수 있다. **DRY RUN**으로 돌아가면 서보를 정지하고 제어 연결을 해제하며, 같은 창에서 다시 조작을 미리 볼 수 있다. MuJoCo 화면은 RTDE 제어 루프와 별도 프로세스에서 그린다.

SpaceMouse를 처음 연결하거나 세션을 다시 열었을 때 **상태 확인 대기**가 보이면 Clutch(기본 오른쪽 1번)를 한 번 눌렀다 놓는다. 두 버튼에서 모두 손을 뗀 상태로 **REAL RUN · 실기 구동**을 누른다. 패널은 전환 중이라는 문구를 표시하고, 연결되면 선택된 모드를 바꾼다. 전환에 실패하면 버튼 아래에 사유가 표시된다.

모드를 바꾸면 이전 목표가 지워진다. Clutch를 놓았다가 다시 누르면 현재 위치에서 시작한다. **세션 종료** 또는 창 닫기로 종료한다. 실기에서 패널과 MuJoCo 창 없이 CLI로 조작하려면 `--no-panel`을 사용한다. 실기를 직접 제어 모드로 시작하는 기존 옵션은 `--enable-motion`이다. 시뮬레이션의 `--headless`는 두 창을 모두 생략한다.

실기 뷰어 왼쪽 위의 `DRY RUN · Preview`와 `REAL RUN · Measured` 표시로 현재 화면을 구분한다. REAL RUN에서 팔은 실측 관절각을, 색깔 좌표축은 컨트롤러가 보고한 현재 TCP의 위치와 방향을 보여준다. 실기 구동 중 운전·안전 상태 검사가 실패하거나 서보 명령이 거절되면 제어 연결을 해제한다. 자세 수신이 정상이면 패널과 뷰어는 수신 전용 DRY RUN을 유지하고 패널에 중단 사유를 표시한다. 다시 구동하려면 펜던트에서 로봇 상태와 원인을 확인한 뒤 위의 장치별 절차로 REAL RUN을 선택한다.

REAL RUN에서 로봇이 목표를 허용했어도 안전 검사 응답에 150 ms 이상 걸리면 해당 목표를 폐기하고 진행 중인 servo를 정지한다. 정지와 RTDE 상태가 정상이면 패널에 검사 종류와 소요 시간이 표시된다. Clutch를 놓았다가 다시 누르면 같은 REAL RUN에서 조작을 이어갈 수 있다. Joint 링은 새로 잡는다. 실기 피드백까지 정체되면 패널은 제어 연결을 해제하고 DRY RUN에서 새 실측 자세를 기다린다. 전환 중 입력은 폐기한다.

### 로봇 연결 시 Payload와 TCP Speed 비교

패널의 **TCP Speed**에서 로봇에 설정된 **RTDE Payload**(kg)와 **Flange CoG**(mm)를 확인한다. 로봇 설정이 바뀌면 MuJoCo에도 새 값을 적용한다. Impedance Control의 DRY RUN은 flange 좌표계의 CoG에 놓인 point mass로 하중을 모델링한다. Position Control의 DRY RUN은 기존 kinematic preview를 사용한다. Payload feedback이 끊기면 마지막으로 적용한 값을 유지하고 패널에 수신 상태를 표시한다.

실기와 DRY RUN의 속도를 비교하려면 **REAL RUN**을 선택하고 팔이 정지한 자세에서 SpaceMouse Clutch를 누른 채 한 번 조작한다. MuJoCo에서 실측 joint 및 TCP 자세, 동일한 SpaceMouse 입력, Input Scale, Control Law와 Gains로 DRY RUN을 병행한다. **TCP Speed**의 **Live**에서 실기와 DRY RUN 각각의 linear speed(mm/s)와 angular speed(°/s)를 확인한다. 실기 속도의 출처는 RTDE `actual_TCP_speed`다. Clutch를 놓으면 **Last Clutch · Mean**에 같은 시간 구간의 평균이 남는다. 비교에 필요한 데이터가 누락되면 **Comparison unavailable**이 표시되며, 다음 Clutch에서 새로 비교한다.

### Command Mode와 Impedance Control

**Target Control → Command Mode**에서 TCP 또는 Joint의 Delta/Absolute 입력을 선택한다. Clutch와 Gripper 버튼을 놓은 채 선택하면 같은 세션에서 축 이름, 단위, 실측값이 바뀐다. 이전 모드의 입력값과 목표는 지워진다. Absolute 모드에서 패널로 수치를 입력할 때는 **Load Measured**부터 시작한다.

**Target Control → Control Law**에서 **Position Control** 또는 **Impedance Control**을 선택한다. Clutch와 Gripper 버튼을 놓고 선택하면 현재 Command Mode에서 이전 목표를 지운다. Absolute 모드에서 수치를 입력하려면 새 실측값을 불러온 뒤 목표를 적용한다. 노트북의 `COMMAND_MODE`·`CONTROL_LAW`와 CLI의 `--command-mode`·`--control-law`는 시작값을 정한다. CLI와 실기 노트북의 기본 조합은 `eef-delta`와 `position`이다. 시뮬레이션 노트북은 Joint 링을 바로 조작할 수 있도록 `joint-delta`와 `position`으로 시작한다.

MuJoCo와 실기 TCP 모드에서는 같은 실행 모드에서 Control Law를 전환할 수 있다. 실기에서 **Joint Impedance**에 들어가거나 나올 때는 로봇에서 실행하는 프로그램이 달라진다. 같은 패널에서 **DRY RUN → Control Law 또는 Command Mode 선택 → REAL RUN** 순서로 전환한다.

**SpaceMouse 세션의 Joint 조작**은 MuJoCo 뷰어에서 한다. **Joint Delta** 또는 **Joint Absolute**를 선택한 뒤 J1–J6 중 하나의 링을 마우스 왼쪽 버튼으로 잡고 돌린다. 선택한 관절의 목표 각도만 바뀐다. **SIM RUN**과 **DRY RUN**에서는 마우스로 드래그한다. DRY RUN에서 마우스를 놓으면 가상 팔이 기준 자세로 돌아간다. **REAL RUN**에서는 물리 Clutch를 먼저 누르고 링을 새로 잡아야 한다. 마우스 버튼이나 Clutch를 놓으면 조작이 끝난다.

시뮬레이션에서 Joint 링을 사용하거나 SpaceMouse로 TCP를 조작하려면 저장소 루트에서 실행한다.

```bash
python -m vai_robotics.ur5e.teleop --backend sim --input spacemouse --command-mode joint-delta
python -m vai_robotics.ur5e.teleop --backend sim --input spacemouse --command-mode eef-delta --control-law impedance
```

| `--command-mode` | Clutch를 누른 동안의 조작 |
| --- | --- |
| `eef-delta` | 장치의 6축 입력 또는 패널의 변화량으로 현재 TCP 목표를 이동·회전한다. 회전 증분은 베이스 좌표계에서 합성한다. |
| `eef-absolute` | **Load Measured**로 시작해 베이스 기준 TCP 위치(mm)와 rotation vector(°)를 편집한 뒤 **Apply Target**을 누른다. |
| `joint-delta` | SpaceMouse 세션에서 링을 돌린다. Quest는 이동 X/Y/Z로 J1–J3, 회전 X/Y/Z로 J4–J6을 조작한다. 패널에서는 관절별 변화량(°)을 입력한다. |
| `joint-absolute` | SpaceMouse 세션에서 링을 돌리거나, **Load Measured**로 여섯 관절각을 불러와 편집한 뒤 Clutch를 누른 채 **Apply Target**을 선택한다. |

**Apply Target**은 누를 때 한 번 반영된다. 물리 Clutch로 조작할 때는 누르고 있는 동안 속도 제한 안에서 목표에 접근하고, 놓거나 입력이 끊기면 목표를 지운다. 다음 조작은 그때의 실측 자세에서 시작한다. Python에서는 `controllers.TeleopController.update(sample, now, values=...)`로 같은 경로에 한 번에 여섯 값을 입력한다. EEF 값은 [x, y, z, rx, ry, rz] 순서로 m·rad, 관절값은 J1부터 J6 순서로 rad를 사용한다.

**TCP Absolute + Impedance Control**에서 **Hold TCP without Clutch**를 한 번 클릭하면 현재 TCP 자세를 목표로 잡고, 다시 클릭하면 해제한다. SIM RUN과 DRY RUN에서 사용할 수 있다. 새 목표를 지정하려면 켠 상태에서 **Load Measured → Apply Target**을 사용한다. SIM RUN에서는 MuJoCo에서 손목이나 그리퍼를 Ctrl+오른쪽 드래그한 뒤 놓으면 복원 동작을 볼 수 있다. 로봇 연결 DRY RUN은 실측 자세에서 시작하는 가상 팔에 적용된다. REAL RUN에서는 물리 Clutch를 사용한다.

`--control-law position`은 관절 또는 TCP 위치를 추종한다. `impedance`는 각 축에서 `Stiffness × position error − Damping × measured velocity`로 출력을 계산한다. Cartesian Impedance는 베이스 기준으로 TCP에 가할 힘과 모멘트를, Joint Impedance는 여섯 관절 각각에 가할 토크를 계산한다. [제어식과 출력 한계](impedance.py)

#### MuJoCo에서 TCP Impedance 테스트

**SIM RUN**에서 **TCP · Absolute → Impedance Control**을 선택하고 Clutch를 누른다. MuJoCo 뷰어에서 RG2를 **Ctrl + 오른쪽 드래그**하면 외력이 가해진다. Clutch를 유지한 채 마우스를 놓으면 가상 팔이 원래 TCP Target으로 돌아가는 응답을 볼 수 있다.

#### TCP Admittance

**Target Control → TCP · Absolute → TCP Admittance**를 선택한다. Clutch를 놓고 **TCP Admittance · XYZ**에서 Virtual Mass, Damping, Stiffness, Force Deadband를 편집한 뒤 **Apply Settings**를 누른다. 기본값은 11.25 kg, 30 N·s/m, 300 N/m, 2 N이며 XYZ에 동일하게 적용된다.

- Clutch를 누르면 그 시점의 실측 TCP가 equilibrium이 된다. RG2에 가한 외력으로 Base XYZ가 움직이고 angular velocity 명령은 0이다. Clutch를 누른 채 손을 떼면 Stiffness가 기준점으로 되돌린다. Stiffness를 0으로 설정하면 Damping으로 감속한다. Clutch를 놓으면 정지하고 다음 Clutch 입력에서 기준점을 새로 잡는다.
- **SIM RUN / DRY RUN**에서는 MuJoCo에서 RG2를 **Ctrl + 오른쪽 드래그**해 가상 외력을 준다. 패널의 **Hold TCP without Clutch**를 켜면 마우스만으로도 시험할 수 있다. 로봇에 연결한 DRY RUN에서는 외력과 움직임 모두 가상 팔에 적용된다.
- **REAL RUN**에서는 장착된 RG2의 Payload·CoG가 설정된 상태에서, 정지한 도구에 손을 떼고 물리 Clutch를 누른다. 시작 시 측정 force가 2 N을 넘으면 거부한다. 장착 상태에서 무접촉 force가 높으면 Payload·CoG와 센서 영점을 확인한다. 측정 중 자동으로 영점을 변경하지 않는다.
- Python이 동일 RTDE packet의 실측 pose, TCP velocity, force, joint angles를 읽고, force deadband와 실제 TCP 변위를 사용해 속도를 계산한다. 목표 주기는 50 Hz이고 XYZ 속도·가속도 norm은 0.06 m/s와 0.3 m/s²로 제한한다. 60 ms를 초과한 sample, 20 N을 초과한 외력, singularity 또는 joint speed 한계에서 정지한다. 실기에는 ur_rtde의 `speedL`을 쓰고 Clutch 해제 시 `speedStop`을 보낸다. Arm Safety 및 RTDE watchdog도 적용된다.
- REAL RUN의 TCP Speed Comparison은 입력으로 측정한 외력을 MuJoCo에 재생한다. 가상 팔은 속도 추종을 가정한 모델이므로 실제 속도와 차이가 날 수 있다.

[Python 제어식](admittance.py) · [UR 공식 Admittance 예제](https://github.com/UniversalRobots/URScript_Examples/tree/main/admittance-control) · [UR5e nominal DH parameters](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics)

#### Impedance Gains

**Target Control → Control Law → Impedance Control**을 선택하고 **TCP Impedance · Stiffness/Damping** 또는 **Joint Impedance · Stiffness/Damping**을 펼친다. 축별 값을 편집한 뒤 Clutch와 Gripper 버튼을 놓고 **Apply Gains**를 누른다. 다음에 Clutch를 누르면 현재 자세에서 새 Gains로 시작한다. Absolute 모드에서는 **Load Measured**로 현재 자세를 불러온 뒤 목표를 입력한다. TCP와 Joint 설정은 한 세션 안에서 별도로 유지되며, 새 세션은 다음 기본값으로 시작한다.

| 조절할 축 | Stiffness 기본값 | Damping 기본값 |
| --- | --- | --- |
| TCP 이동 X, Y, Z | 각 300 N/m | 각 30 N·s/m |
| TCP 회전 Rx, Ry, Rz | 각 8 N·m/rad | 각 1.5 N·m·s/rad |
| 관절 J1–J6 순서 | 40, 45, 35, 12, 10, 8 N·m/rad | 10, 10, 8, 2.5, 2, 1.6 N·m·s/rad |

기본값에서 X축 오차가 +5 mm이면 정지 상태의 요청 힘은 +1.5 N이다. 같은 오차에서 TCP가 +X로 20 mm/s 이동 중이면 Damping 항이 0.6 N을 빼서 +0.9 N을 요청한다. 패널의 편집 상한은 이동축당 3000 N/m와 400 N·s/m, 회전축당 100 N·m/rad와 22 N·m·s/rad다. TCP force 벡터의 상한은 15 N, torque 벡터의 상한은 2 N·m다. [기본값과 입력 범위](impedance_gains.py)

**SIM RUN**에서는 MuJoCo가 힘을 적용한 뒤의 움직임을 볼 수 있다. **DRY RUN**에서 Impedance Control을 선택하면 별도의 MuJoCo 상태에서 같은 Stiffness와 Damping으로 가상 팔을 움직인다. TCP 미리보기에는 실기와 같은 축별 Speed Limit이 적용된다. 패널의 Target은 입력으로 생성한 목표이고, 화면의 가상 팔은 그 목표를 따라가는 예측 자세다. 로봇에 연결한 DRY RUN에서 Measured는 RTDE 실측값을 표시한다. 장착된 tool의 payload, 접촉 상태, UR 내부 force controller에 따라 미리보기와 실측 속도에 차이가 날 수 있다. Clutch를 놓으면 즉시 기준 자세로 돌아간다.

**TCP Absolute + Impedance**는 Clutch를 누른 시점의 실측 TCP 자세를 평형점으로 저장한다. Clutch를 유지하는 동안 외력이 팔을 밀어도 평형점은 유지되며, **Apply Target**으로 새 목표를 지정할 수 있다.

**TCP Delta + Impedance**에서는 SpaceMouse를 움직이는 동안 평형점이 이동하고, 스틱을 중앙에 놓으면 마지막 평형점을 유지한다. 장애물에 팔이 막힌 동안에도 입력을 계속 주면 평형점은 계속 이동한다. Clutch를 놓으면 추종이 끝난다. Input Scale 100%에서 한 축으로 끝까지 민 SpaceMouse 입력은 80 mm/s에 해당한다.

두 모드 모두 패널의 `Target`은 현재 평형점이고 `Measured`는 실측 자세다. 실기의 `forceMode` 속도 상한은 축당 이동 60 mm/s, 회전 0.25 rad/s다. [TCP 목표 계산](controllers.py) · [실기 forceMode 설정](real.py)

### 실물 UR5e 연결

1. 조작 PC와 UR 컨트롤러를 서로 통신할 수 있는 네트워크에 연결한다. 티치 펜던트의 네트워크 설정에서 **UR 컨트롤러의 IP**를 확인해 실기 노트북의 `ROBOT_IP` 또는 CLI의 `--robot-ip`에 입력한다. Quest를 함께 쓰면 `--quest-host`에는 헤드셋에서 접속할 **조작 PC의 주소**를 입력한다.
2. `--backend real`로 실행하면 PC가 `ur-rtde`의 수신 인터페이스로 컨트롤러의 RTDE 포트(TCP 30004)에 접속해 6개 관절 각도와 TCP 자세를 읽는다. 패널의 실측 TCP와 미리보기 가상 팔의 초기 자세를 확인한다. 기본 DRY RUN은 이 읽기 연결만 사용한다.
3. 실기를 움직이기 전 TCP·페이로드·안전 평면·작업 공간을 확인하고, 펜던트에서 원격 제어 모드를 설정한 뒤 실행 중인 프로그램을 정지한다. **REAL RUN**에서 Position Control은 TCP에 `servoL`, 관절에 `servoJ`를 사용한다. Cartesian Impedance는 현재 TCP를 원점으로 베이스 축과 정렬한 좌표계에서 계산한 힘과 모멘트를 `forceMode`에 전달한다. Clutch를 놓으면 해당 모드를 정지한다. [ur_rtde 명령 사양](https://sdurobotics.gitlab.io/ur_rtde/pages/reference/api.html)

Joint Impedance는 UR5e의 PolyScope 5.23 이상에서 제공하는 URScript `direct_torque`를 사용한다. **REAL RUN**으로 전환할 때 PC가 Dashboard(29999)로 버전과 원격 모드를 확인하고, 상태 확인 후 30002 포트로 전용 스크립트를 전송한다. 로봇에서 PC의 임시 TCP 포트로 연결할 수 있어야 한다. PC는 목표 관절각과 여섯 축의 Stiffness와 Damping을 한 명령으로 보낸다. 로봇은 자체 500 Hz 루프에서 실측 각도와 속도로 토크를 계산한다. 목표 갱신이 150 ms 동안 끊기면 스크립트가 중단 처리한다. [URScript 직접 토크 명령](https://www.universal-robots.com/manuals/EN/HTML/SW5_23/Content/prod-scriptmanual/all_scripts/direct_torque.htm)

검증 범위는 MuJoCo 물리 응답과 모의 실기 인터페이스다. 실물에서의 힘 응답, 페이로드 보상 및 관절 토크 루프는 해당 펌웨어와 장착 툴로 시운전 검증이 필요하다.

### OnRobot RG2 연결과 조작

**Input Device → RG2 Visual Mount**에서 손목 flange를 기준으로 MuJoCo의 RG2 장착 자세를 맞춘다. 기본 자세에서는 손가락이 flange +Z 방향으로 뻗고 Y 방향으로 벌어진다. 실제와 화면의 손가락이 같은 방향으로 뻗지만 벌어지는 선이 직각이면 **Yaw (°)** 를 90으로 바꿔 비교한다. 그리퍼 몸체가 통째로 옆을 향한다면 **Roll (°)** 또는 **Pitch (°)** 를 조절한다. X/Y/Z는 flange 좌표계에서 그리퍼 베이스의 위치(mm)이고, Roll/Pitch/Yaw는 고정된 flange X/Y/Z축 순서로 적용하는 회전이다.

**Apply**는 RG2 시각 모델 전체에 적용하며 로봇 IP별로 저장한다. 이전에 저장한 Jaw rotation은 Yaw로 이어진다. **Reset**은 기본 위치와 방향을 복원한다. 실물 active TCP와 payload CoG는 로봇 설정을 사용한다.

실물 그리퍼를 함께 쓰려면 **OnRobot Compute Box의 IP**를 실기 노트북의 `GRIPPER_IP`에 입력하거나 CLI에 `--gripper-ip`로 전달한다. 팔의 `ROBOT_IP`와 별도로 설정하는 Modbus TCP 연결이다(포트 502, 단일 그리퍼 장치 ID 65). 그리퍼 주소를 생략해도 팔을 조작할 수 있으며, 이때 실물 RG2의 개도 수신과 구동은 꺼져 있다. 아래 명령은 현재 워크스테이션의 주소를 사용한다.

```bash
ROBOT_IP=192.168.0.252
GRIPPER_IP=192.168.0.72
python -m vai_robotics.ur5e.teleop --backend real --input spacemouse \
  --robot-ip "$ROBOT_IP" --gripper-ip "$GRIPPER_IP" --gripper-force-n 40
```

Quest에서는 선택한 손(기본 오른손)의 **검지 트리거**를 당기면 닫히고 놓으면 열린다. 측면 grip은 팔 이동용이다. 팔을 멈춘 채 그리퍼만 조작하거나, 트리거를 누른 채 grip을 잡아 물체를 옮길 수 있다. 시작·모드 전환·추적 복구 후에는 grip과 트리거를 놓아 추적 상태를 확인한 뒤 다시 누른다. 패널의 **Input Device → Gripper**에 트리거 상태와 RG2 개도가 표시된다.

SpaceMouse의 **0번과 1번을 함께 누르는 동안 그리퍼 닫힘을 요청한다**. Compact에서는 왼쪽이 0번, 오른쪽이 1번이다. TCP Delta에서 두 버튼을 누른 채 캡을 움직이면 물체를 잡은 상태로 팔을 이동할 수 있다. `--button`은 팔 Clutch 버튼 번호를 바꾼다. Gripper에는 항상 0번과 1번을 함께 사용한다.

실기와 시뮬레이션 모두 `--gripper-force-n`으로 RG2 파지력을 설정한다(기본 40 N, 범위 3–40 N). 노트북에서는 `GRIPPER_FORCE_N`을 바꾼다. 예를 들어 `python -m vai_robotics.ur5e.teleop --backend sim --input spacemouse --dry-run --gripper-force-n 40`으로 실기와 같은 설정을 미리 볼 수 있다.

**DRY RUN**에서 Quest 트리거를 당기거나 SpaceMouse의 두 버튼을 함께 누르면 설정 파지력과 현재 개도에 해당하는 제조사 속도 곡선을 따라 가상 그리퍼가 닫힌다. 완전히 열려 있을 때는 천천히 움직이고 닫힐수록 빨라진다. 40 N에서 110 mm를 전부 닫는 데 약 1.1–1.2초, 50 mm에서 닫는 데 약 0.4초가 걸리는 모델이다. 트리거 또는 SpaceMouse 버튼 하나를 놓으면 즉시 실물 RG2의 현재 개도 또는 보존된 SIM RUN 개도로 돌아간다. 실측값이 끊기면 마지막 기준 개도를 사용하며, 실측 이력이 없으면 110 mm에서 시작한다. [OnRobot RG2 데이터시트 3쪽의 속도 곡선](https://onrobot.com/storage/datasheets/rg2/datasheet_rg2_v1.8_en.pdf#page=3)

**SIM RUN**과 **REAL RUN**에서는 패널의 **Open Width**를 0–110 mm 범위에서 0.1 mm 단위로 설정한다. 기본값은 75 mm다. 트리거를 당기거나 SpaceMouse의 두 버튼을 함께 누르면 0 mm로 닫고, 트리거 또는 SpaceMouse 버튼 하나를 놓으면 설정한 폭으로 이동한다. 값을 바꾸면 다음 열림 명령부터 적용된다. SIM RUN에서는 가상 그리퍼가 설정한 폭에 도달할 때까지 움직인다. REAL RUN에서는 Compute Box에 목표 개도와 설정 파지력을 전송하고, 패널에 실측 개도를 표시한다. DRY RUN에서 버튼을 놓으면 현재 기준 개도로 즉시 돌아간다.

RG2 메시는 오사카대 Harada 연구실의 모델을 사용한다. 최대 열림 명령 110 mm에서 메시의 안쪽 패드 간격은 약 104 mm다. 손가락 링크는 시각화용이다. [모델 출처와 라이선스](assets/README.md#onrobot-rg2)

## 시연 데이터셋 기록

SpaceMouse 또는 Quest로 한 번 시연한 동작을 로컬 LeRobot v3 Dataset의 Episode로 저장할 수 있다. `ri_motion_v5_py312` 환경(LeRobot 0.6.1)에서 저장소 루트를 기준으로 실행한다. [환경 설정](../../SETUP.md)

```bash
python -m vai_robotics.ur5e.teleop --backend sim --input spacemouse \
  --record-dir datasets/ur5e --record-task 'Pick up the block'
```

1. **SIM RUN** 또는 **REAL RUN**을 선택하고 시연 시작 자세를 잡는다. 실기 세션의 기본 시작 모드는 **DRY RUN**이다. 녹화 설정만으로 실기 구동이나 기록이 시작되지는 않는다.
2. **Recording → Record** 또는 Quest 왼손 **X**를 누르고 **Recording**이 표시되면 시연한다. **Save Episode** 또는 **X**를 다시 누르면 저장한다. grip과 트리거를 놓으면 저장 완료 후 Initial pose로 자동 복귀한다. **Discard** 또는 왼손 **Y**는 현재 시연을 폐기한다. 기본 6,000 Frame(50 Hz 기준 120초)에 도달해 자동 저장할 때도 복귀하며, 길이는 `--record-max-seconds`로 바꾼다. 저장을 요청하기 전에 세션을 닫으면 진행 중인 Episode는 폐기된다.
3. 같은 설정으로 **Record**와 **Save Episode**를 반복하면 동일 Dataset에 Episode가 추가된다. 기록 중 **DRY RUN**으로 돌아가거나 Command Mode 또는 Control Law를 바꾸면 전환 전까지 수집된 Frame이 하나의 Episode로 저장된다. 새 설정에서 시연을 시작할 때 **Record**를 다시 누른다.

**Initial pose**의 기본값은 세션을 시작한 뒤 처음 수신한 J1–J6 실측값이다. 로봇을 원하는 자세로 이동해 버튼을 놓고 **Capture pose**를 누르면 현재 관절각을 고정한다. 캡처 자체로 로봇이 움직이지 않는다. 캡처값은 이 체크아웃의 `.cache/ur5e/initial_poses/`에 실기 IP별로 저장하며 시뮬레이션은 별도로 관리한다. **Use session pose**는 저장된 캡처를 지우고 이번 세션의 시작 자세를 선택한다. 여섯 각도를 직접 지정하려면 노트북의 `INITIAL_JOINTS_DEG` 또는 CLI의 `--initial-joints-deg J1 J2 J3 J4 J5 J6`에 도(°) 단위 값을 넣는다. 다음 실행에서 직접 지정한 값, 저장된 캡처, 세션 시작 자세 순으로 적용한다. 패널에서 현재 선택한 기준과 각도를 확인할 수 있다.

수동 복귀는 오른손 **A** 한 번 또는 패널의 **Initial pose**로 요청한다. 복귀 중 **Cancel return** 또는 grip·트리거를 누르면 중단한다. **REAL RUN**에서는 먼저 그리퍼를 Open Width까지 열고(최대 2초) 팔을 움직이므로, 물고 있던 물체는 그 자리에 떨어진다. 저장 후 조작 입력 해제를 기다리는 시간은 최대 2초다. 시간이 지나면 **Initial pose**로 다시 요청한다. 복귀 구간은 에피소드에서 제외된다. **DRY RUN**에서는 가상 팔로 경로를 볼 수 있고, **REAL RUN**에서는 관절별 최대 20°/s로 움직인다. 복귀 전에 MuJoCo 모델의 접촉과 관절 범위를 검사하고 실기에서는 UR에 설정된 안전 한계도 확인한다. 현장의 테이블·지그·파지 물체는 모델에 포함되지 않으므로 첫 실기 복귀 전에 이동 공간을 확인한다. 실기의 Joint Impedance 전용 제어 프로그램을 사용 중이면 DRY RUN에서 Position Control을 선택한 뒤 REAL RUN으로 전환해 복귀한다.

`--record-dir` 기본값은 `datasets/ur5e`, `--record-task` 기본값은 `UR5e teleoperation`이다. 실제 Dataset 디렉터리는 `<record-dir>/<sim|real>/<command-mode>-<control-law>`다. 노트북에서는 `RECORD_DIR`, `RECORD_TASK`, `RECORD_CAMERAS`를 설정한다. 기본값은 로봇 상태와 명령만 기록한다.

[pi05_droid를 파인튜닝할 시연](../pi05_droid/finetune/README.md)은 `--for-pi05`를 붙여 녹화한다. 정책이 쓰는 USB RealSense 두 대, 시작 자세와 그리퍼 설정을 `experiment.toml`에서 읽는다. Quest로 조작하면 영상과 녹화 버튼을 한 창에 모은 녹화 화면이 열린다.

그 밖의 영상이 필요하면 실행 중인 AI Worker ZMQ Camera Publisher의 주소를 `--record-camera "wrist=tcp://${CAMERA_HOST}:5571"` 형식으로 추가한다. `CAMERA_HOST`와 포트는 해당 Publisher 설정에 맞춘다. 여러 카메라는 옵션을 반복하고 서로 다른 이름을 사용한다. 매 제어 주기마다 가장 최근에 수신한 RGB Frame을 사용하며, Stereo 스트림은 왼쪽 영상을 저장한다. 기록 중 카메라 수신이 250 ms를 넘겨 끊기거나 해상도가 바뀌면 해당 Episode의 기록이 중단된다. 카메라의 이름·해상도나 RG2 사용 여부를 바꾸면 다른 `--record-dir`을 지정한다.

| Frame 필드 | 저장값 |
| --- | --- |
| `observation.state` | 관측한 J1–J6 각도(rad). 시뮬레이션과 RG2를 연결한 실기에서는 마지막에 RG2 개도(mm)를 추가한다. |
| `observation.eef_pose` | 베이스 기준 TCP의 xyz(m)와 quaternion(w, x, y, z). |
| `action` | TCP 모드는 절대 TCP 목표(xyz m, quaternion wxyz), Joint 모드는 절대 J1–J6 목표(rad). Delta 입력도 적용된 절대 목표로 기록한다. RG2를 사용하는 Dataset에서는 마지막 값이 목표 개도(mm)다. |
| `control.active` | 해당 Frame에서 팔 제어가 활성화됐는지 표시한다. 비활성 Frame은 관측한 팔 자세를 유지 목표로 기록한다. |
| `control.elapsed_s` | Episode 첫 Frame부터의 실제 경과 시간(s). monotonic clock을 사용한다. |
| `control.stiffness`, `control.damping` | Impedance 모드에서 각 Frame에 적용된 축별 Gains. TCP는 X/Y/Z/Rx/Ry/Rz, Joint는 J1–J6 순서다. |
| `observation.images.<name>` | 설정한 각 카메라의 RGB 영상. |

LeRobot의 기준 FPS는 50 Hz다. 다음 예시는 위 명령으로 저장한 Dataset에서 첫 Frame을 읽는다.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path("datasets/ur5e/sim/eef-delta-position")
ds = LeRobotDataset("local/ur5e", root=root, video_backend="pyav")
frame = ds[0]
print(ds.meta.total_episodes, len(ds))
print(frame["observation.state"], frame["observation.eef_pose"], frame["action"])
```

### 앞 카메라 위치 맞추기

카메라가 움직였으면 이어서 녹화하기 전에 시연 때의 자리로 되돌린다.

```bash
python -m vai_robotics.ur5e.camera_alignment --robot-ip <UR 주소> --phone
```

가장 최근 데이터셋의 마지막 시연과 비교해서 어느 쪽으로 몇 도, 몇 mm 움직여야 하는지 실시간으로 보여준다. 다른 시연과 비교하려면 `--dataset`과 `--episode`를 준다. 이 프로그램은 로봇을 직접 제어하지 않는다.

- 관절각을 아는 로봇의 윤곽으로 카메라 위치를 계산하므로 테이블 위의 물체는 달라도 된다. 로봇이 영상의 초록 선에 겹치면 맞는 것이다.
- **마지막에는 시작 자세(A 버튼)에서 맞춘다.** 이때는 같은 카메라를 다시 재도 0.3 mm, 0.03° 안에서 같다. 다른 자세에서는 1 cm, 1° 정도 틀릴 수 있다.
- **시작 자세로 이동** 버튼은 열려 있는 녹화 창에 복귀를 요청한다. 녹화 창의 같은 버튼과 똑같이 동작하므로 그쪽에서 REAL RUN을 켜야 팔이 움직이고, 그리퍼가 먼저 열린다. 움직이는 동안에는 **이동 중지**로 바뀐다. 휴대폰 화면에는 이 버튼이 없다.
- 5 mm와 0.3° 안에 들면 "맞음"으로 표시한다. 카메라가 5° 넘게 돌아가 있으면 못 찾을 수 있으므로, 먼저 초록 선을 보고 대강 맞춘다.
- 녹화 창이 열려 있으면 그 창의 영상을 쓰고, 없으면 카메라를 직접 연다. 직접 연 동안에는 녹화 창이 카메라를 쓸 수 없다.
- `--phone`은 같은 화면을 휴대폰에서 볼 수 있게 한다. 창의 QR 코드로 연다. 비밀번호가 없어서 로봇과 같은 네트워크에 있으면 누구나 영상을 볼 수 있다. 열리지 않으면 PC 방화벽에서 8090 포트를 허용한다.

## 장치 조작

| 장치 | 시작과 조작 |
|---|---|
| Quest 3 | PC와 헤드셋을 같은 네트워크에 연결한다. Quest Browser로 콘솔에 표시된 HTTPS 주소에 접속하고 인증서를 신뢰한 뒤 WebXR 세션을 시작한다. 추적이 잡힌 상태에서 로봇을 바라보고 grip을 놓아 기준 방향을 잡는다. 기본 오른손의 **측면 grip**을 누른 채 손을 옮기거나 돌린다. 왼손은 `--hand left`로 선택한다. |
| SpaceMouse | PC에 USB 케이블이나 수신기를 연결한다. 시작할 때 **1번 버튼(Compact는 오른쪽)을 한 번 눌렀다 놓는다**. 다시 버튼을 누른 채 캡을 밀거나 비튼다. 캡 변위가 TCP 이동·회전 속도를 결정한다. 패널에서 `버튼 1: 누름`과 `버튼 1: 놓음`을 확인할 수 있다. 버튼 번호는 0부터 시작한다. 0번을 쓰려면 CLI에 `--button 0`을 추가하거나 노트북에서 `BUTTON = 0`으로 설정한다. |

Quest는 **Input Device → 앞뒤·좌우 반전 (180°)** 이 켜진 상태로 시작한다. 로봇을 바라보고 기준 방향을 잡은 뒤 손을 앞으로 밀면 베이스 +X, 오른쪽으로 밀면 −Y, 위로 올리면 +Z로 움직인다. 체크를 해제하면 기존 방향(앞 −X, 오른쪽 +Y, 위 +Z)으로 조작한다. 손목 회전축에도 같은 방향 변환을 적용한다. 조작 중 설정을 바꾸면 현재 조작이 끝난다. grip을 놓았다 다시 잡으면 현재 자세에서 새 방향으로 시작한다.

SpaceMouse는 캡을 앞으로 밀면 베이스 −X, 오른쪽으로 밀면 +Y, 위로 올리면 +Z 방향이다. SIM RUN과 REAL RUN에서는 Clutch를 놓으면 그 위치에서 정지한다. 추적 소실·입력 만료 후에는 Clutch를 놓았다 다시 누른다. 종료는 `Ctrl+C` 또는 조작 패널의 **세션 종료**다.

공통 루프는 50 Hz에서 입력을 처리하며 TCP 목표 변화율을 최대 0.10 m/s, 0.60 rad/s로 제한한다. 실기에서는 목표와 피드백 간 거리·각도, UR이 보고한 안전 상태와 목표 도달 가능성을 검사한다. 제어 프로세스의 명령이 끊기면 UR 컨트롤러의 RTDE watchdog이 제어 프로그램을 정지시킨다.

## 코드 구조

| 확인할 동작 | 담당 코드 |
| --- | --- |
| CLI 옵션, 장치·뷰어 연결과 종료, 50 Hz 실행 주기 | [teleop.py](teleop.py) |
| Quest 자세 및 SpaceMouse HID 보고서를 베이스 좌표계의 입력으로 변환 | [inputs/quest.py](inputs/quest.py), [inputs/spacemouse.py](inputs/spacemouse.py) |
| 한 주기 안에서 패널 요청, 팔·그리퍼 제어, 화면 갱신을 처리하는 순서 | [teleop_session.py](teleop_session.py)의 `TeleopSession.step()` |
| Clutch 재활성화 조건, TCP·관절 목표와 속도 제한, Control Law 선택 | [controllers.py](controllers.py)의 `TeleopController.update()` |
| MuJoCo에 힘·토크 적용, 실기 RTDE와 관절 토크 명령 전송 | [sim_teleop.py](sim_teleop.py), [real.py](real.py), [joint_writer.py](joint_writer.py) |
| 패널 프로세스의 요청·응답 통신 | [teleop_panel.py](teleop_panel.py) |
| Qt 화면 배치와 상태 표시, 축별 Stiffness·Damping 편집, 패널 스타일 | [panel/window.py](panel/window.py), [panel/impedance_editor.py](panel/impedance_editor.py), [panel/style.qss](panel/style.qss) |
