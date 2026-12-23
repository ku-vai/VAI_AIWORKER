# FFW-SG2 원시 관절값 읽기

조작 PC에서 AI Worker의 ROS 2 `/joint_states`를 한 번 구독해 관절 이름, 위치, 단위를 한 줄씩 출력한다. 대시보드를 열거나 팔을 움직일 필요가 없다. 명령 포트와 토크 서비스를 사용하지 않는다.

## 한 번 읽기

`AGENTIC_SG2_SENSOR_SSH`에 센서 연결에 쓰는 로봇의 SSH 호스트를 지정한다. 이미 설정했다면 이 단계를 건너뛴다. SSH 호스트 키가 등록된 PC에서 실행하며 로봇의 `ai_worker` 컨테이너와 ROS 관절 발행기가 실행 중이어야 한다.

```bash
export AGENTIC_SG2_SENSOR_SSH=robot-host.local  # 실제 SSH 호스트로 변경
```

아래 블록 전체를 한 번에 실행한다. 이 장비는 ROS 2 Jazzy, 도메인 30, Zenoh를 사용한다.

```bash
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 "$AGENTIC_SG2_SENSOR_SSH" \
   'docker exec -i ai_worker bash -s' <<'ROS'
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source /root/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=30 RMW_IMPLEMENTATION=rmw_zenoh_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
timeout 8s ros2 topic echo /joint_states sensor_msgs/msg/JointState \
  --once --qos-reliability best_effort --full-length --no-daemon |
python3 -c '
import math, sys, yaml
msg = next(yaml.safe_load_all(sys.stdin), None)
if not msg:
    sys.exit("관절 메시지를 받지 못했습니다.")
names, values = msg["name"], msg["position"]
stamp = msg["header"]["stamp"]
ns = stamp["sec"] * 10**9 + stamp["nanosec"]
if not names or len(set(names)) != len(names) or len(names) != len(values):
    sys.exit("관절 이름 또는 위치 값이 올바르지 않습니다.")
if ns <= 0 or not all(map(math.isfinite, values)):
    sys.exit("시각이나 관절값을 확인하세요.")
print(f"stamp_ns={ns}")
for name, value in zip(names, values):
    unit = "m" if name == "lift_joint" else "rad"
    print(f"{name:22} {value: .9f} {unit}")
'
ROS
```

## 값 해석

[ROS JointState](https://github.com/ros2/common_interfaces/blob/jazzy/sensor_msgs/msg/JointState.msg)의 `name[i]`와 `position[i]`가 한 쌍이다. 발행 순서는 달라질 수 있다. 이 장비에서는 바퀴 6개를 포함한 25개가 수신됐고, [AI Worker의 제어 목록](../../../../VR_teleoperation/package/worker/fixed_quest_protocol.py)은 아래 19개다.

| 대상 | 이름 | 위치 단위 |
| --- | --- | --- |
| 리프트 | `lift_joint` | m |
| 머리 | `head_joint1`, `head_joint2` | rad |
| 왼팔과 오른팔 | `arm_l_joint1` ~ `arm_l_joint7`, `arm_r_joint1` ~ `arm_r_joint7` | rad |
| 좌우 그리퍼 | `gripper_l_joint1`, `gripper_r_joint1` | rad, 구동 관절각 |

- `stamp_ns`는 해당 메시지의 측정 시각이다. 반복해서 읽을 때 이 값이 증가하는지 확인한다. 측정값을 비교할 때는 같은 메시지 안의 리프트, 팔 7축과 그리퍼를 함께 쓴다.
- 원본 메시지 전체가 필요하면 위 블록에서 `timeout` 줄부터 마지막 `ROS` 직전까지를 `timeout 8s ros2 topic echo /joint_states sensor_msgs/msg/JointState --once --qos-reliability best_effort --full-length --no-daemon`으로 바꾼다.
- `stale_joint_state`가 떠도 ROS 메시지는 계속 도착할 수 있다. AI Worker가 관절 범위 초과로 메시지를 거부하면 5560 상태의 마지막 유효 시각이 갱신되지 않는다. 통신 지연도 같은 오류를 낼 수 있으므로 최근 `last_callback_result`와 `last_rejection` 시각·사유를 함께 확인한다. 원시값으로 실물 제어의 피드백 검사를 대체하지 않는다.
