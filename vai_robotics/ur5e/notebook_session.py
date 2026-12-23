"""Run a teleop subprocess and embed its live dashboard in the launching cell."""

import re
import signal
import subprocess

from IPython.display import HTML, display

from .web_dashboard import DASHBOARD_URL_PREFIX


def run_session(command, *, cwd, web_dashboard):
    output = None
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if web_dashboard and output is None and line.startswith(DASHBOARD_URL_PREFIX):
                    url = line.removeprefix(DASHBOARD_URL_PREFIX).strip()
                    if re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}/", url):
                        output = display(HTML(
                            f'<p><a href="{url}" target="_blank" rel="noopener">새 탭에서 대시보드 열기</a></p>'
                            f'<iframe src="{url}" title="UR5e 웹 대시보드" width="100%" height="650" '
                            'style="border:0" allowfullscreen></iframe>'
                        ), display_id=True)
            code = process.wait()
            if code not in (0, -signal.SIGINT, 128 + signal.SIGINT):
                raise subprocess.CalledProcessError(code, command)
        except KeyboardInterrupt:
            pass
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
            if output is not None:
                output.update(HTML("<p>UR5e 웹 세션이 종료되었습니다.</p>"))
