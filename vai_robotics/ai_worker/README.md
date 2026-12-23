# AI Worker

대시보드와 실험 코드는 [Agentic](../agentic/README.md)으로 옮겼다. 기존 명령 호환을 위해 두 진입점만 유지한다.

| 기존 명령 | 새 명령 |
| --- | --- |
| `python -m vai_robotics.ai_worker` | `python -m vai_robotics.agentic` |
| `python -m vai_robotics.ai_worker.robolab` | `python -m vai_robotics.agentic.research.astranomy.native` |

처음 실행하기 전에 [대시보드를 빌드](../agentic/dashboard/README.md)한다. 기본 포트는 8767이며 기록은 계속 `logs/ai_worker/`에서 읽는다.
