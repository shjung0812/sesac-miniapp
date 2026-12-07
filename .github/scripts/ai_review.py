"""push 할 때마다 바뀐 .py 파일과 requirements.md 를 Solar 에 보내 리뷰를 받고, 댓글 본문을 review.md 에 씁니다.

GitHub Actions 의 "Solar에 리뷰 요청" 단계가 실행합니다. 파이썬 기본 모듈만 씁니다.
어떤 경우에도 성공으로 끝나고(빨간 X 없음), 무슨 일이 있었는지는 댓글 본문에 한글로 적습니다.
"""
import json
import os
import re
import subprocess
import urllib.error
import urllib.request

URL = "https://api.upstage.ai/v1/chat/completions"
MODEL = "solar-mini-4-5"
MAX_CHARS = 12000  # Solar 에 보내는 바뀐 내용의 최대 글자 수
MAX_REQ_CHARS = 4000  # 함께 보내는 requirements.md 의 최대 글자 수
TIMEOUT = 60  # Solar 의 답을 기다리는 최대 초
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # 앞 commit 이 없는 첫 commit 은 빈 상태와 비교합니다
OUTPUT = "review.md"

TITLE = "## AI 코드 리뷰\n\n"
NOTICE = "AI가 쓴 리뷰라 틀릴 수 있습니다. 지적을 반영하기 전에 앱에서 직접 확인합니다.\n\n"
NEXT_PUSH = " .py 파일을 바꾼 다음 commit 을 push 하면 다시 리뷰합니다."

NO_KEY = (
    "GitHub Secrets 에 UPSTAGE_API_KEY 가 없어 리뷰하지 않았습니다.\n\n"
    "1. 저장소의 **Settings** 에서 **Secrets and variables**, **Actions** 를 차례로 엽니다\n"
    "2. **New repository secret** 을 누르고 **Name** 에 UPSTAGE_API_KEY, **Secret** 에 내 Upstage API 키를 넣은 뒤 **Add secret** 을 누릅니다\n"
    "3. .py 파일을 바꾼 다음 commit 을 push 하면 리뷰 댓글이 달립니다(바뀐 .py 파일이 없으면 \"변경 없음\" 댓글만 달립니다)\n"
)
NO_CHANGE = "이번 commit 에는 바뀐 .py 파일이 없어 리뷰하지 않았습니다(변경 없음). .py 파일을 바꾼 commit 을 push 하면 리뷰합니다.\n"
FAILED = {
    401: "Solar 가 키를 받지 않았습니다(401). GitHub Secrets 의 UPSTAGE_API_KEY 값이 맞는지 확인합니다.",
    403: "이 키로는 Solar 를 호출할 수 없습니다(403). Upstage Console 에서 크레딧을 확인합니다.",
    429: "요청이 많아 Solar 가 잠시 받지 않았습니다(429). 이번 commit 은 리뷰하지 못했습니다.",
}
TIMED_OUT = f"Solar 가 {TIMEOUT}초 안에 답하지 않아 리뷰하지 못했습니다."
NO_CONNECTION = "Solar 에 연결하지 못해 리뷰하지 못했습니다."
BROKEN = "리뷰를 만드는 중에 문제가 생겼습니다. 계속되면 강사에게 알립니다."
CUT = f"바뀐 내용이 길어 앞부분만 봤습니다(앞 {MAX_CHARS:,}자).\n\n"
CUT_NOTE = "\n(바뀐 내용이 길어 여기서 잘랐다. 잘린 뒤의 줄은 지적하지 않는다)"
LEAK = (
    "> **주의: 키 유출**\n"
    "> 지금 저장소의 파일에 API 키로 보이는 값이 있습니다(파일: {files}). "
    "공개 저장소에 올라간 키는 파일을 지워도 commit 기록에 남으므로 아래 순서대로 바로 합니다.\n"
    "> 1. push 를 멈춥니다\n"
    "> 2. Upstage Console 에서 그 키를 폐기합니다\n"
    "> 3. 새 키를 발급합니다\n"
    "> 4. 노출된 키를 넣어 둔 곳만 새 키로 바꿉니다(2일차 키는 .env 와 GitHub Secrets, 5일차 전용 키는 Streamlit Secrets)\n"
    "> 5. 파일에 적힌 키를 지우고 commit, push 합니다\n"
    "> 6. 강사에게 알립니다\n"
    ">\n"
    "> 키를 파일에서 지운 commit 을 push 하면 이 주의는 더 붙지 않습니다.\n\n"
)

# 키로 보이는 값의 모양. 마지막 괄호 안이 가릴 부분입니다
SECRET_PATTERNS = [
    r"\b(up_[A-Za-z0-9]{16,})",  # Upstage 키 모양(up_ 로 시작한다고 추정)
    r"\b(sk-[A-Za-z0-9_\-]{20,})",  # 다른 AI 서비스 키 모양
    r"\b(gh[pousr]_[A-Za-z0-9]{20,})",  # GitHub 토큰 모양
    r"Bearer\s+([A-Za-z0-9_\-.]{20,})",
    # 2일차 .env 꼴(UPSTAGE_API_KEY=값)과 코드 꼴(UPSTAGE_API_KEY = "값", setdefault("UPSTAGE_API_KEY", "값"))
    r"UPSTAGE_API_KEY[\"'\]]*\s*[=:,]\s*[\"']?((?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{16,})",
    # 이름이 키처럼 보이는 변수에 넣은 값(숫자가 섞인 16자 이상)
    r"(?i)(?:api_?key|secret|token|password)[\"'\]]*\s*[=:]\s*[\"']?((?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{16,})",
    # 따옴표 안의 긴 값(글자와 숫자가 섞인 32자 이상)
    r"[\"']((?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{32,})[\"']",
]

PROMPT = """너는 프로그래밍을 처음 배우는 비개발자가 Codex 로 만든 Streamlit 미니 앱의 코드를 리뷰한다.
학생이 읽는 글이므로 쉬운 말과 합쇼체(~합니다)로 쓴다.
가장 중요한 규칙: 학생은 기능을 하나씩 만들고 그때마다 push 한다. requirements.md 에 있지만 코드에 아직 없는 기능, 버튼, 화면은 다음 commit 에서 만들 것이므로 지적하거나 만들라고 하지 않는다.

[받는 것]
- 이번 commit 에서 바뀐 .py 파일의 차이(diff). 바뀌지 않은 줄도 앞뒤로 함께 와서 작은 파일은 전체가 보인다. 줄 앞의 숫자는 바뀐 뒤 파일의 줄 번호이고, +는 더한 줄, -는 지운 줄이다
- requirements.md(있을 때). 앱이 해야 할 일을 적은 요구사항이다
- 스타터의 app.py 에서는 run_feature 함수가 키 확인과 호출 실패 안내를 맡는다. 기능 함수를 run_feature 로 호출하면 처리한 것으로 본다
- 스타터에서 온 run_feature, error_text, KEY_HELP, 화면 맨 위의 키 경고는 일부러 둔 것이다
- 코드에 적힌 키 값은 [가림] 으로 바뀌어 온다. os.getenv 로 키를 읽는 코드와 .env 에 키를 적으라고 안내하는 문장은 키가 드러난 것이 아니다

[쓰는 것]
1. 잘된 점 한 줄
2. 지적 3개까지. + 로 표시된 줄(이번에 더하거나 바꾼 줄)에서 실제로 잘못 동작하는 곳만 고른다. 나머지 줄은 문맥으로만 읽는다. 고칠 것이 없으면 "지적 없음"이 좋은 리뷰이므로 개수를 채우려고 찾지 않는다. 중요한 것부터 고른다: (1) API 키가 코드나 화면에 드러나는 문제 (2) 빈 입력이나 Solar 호출 실패를 처리하지 않는 문제 (3) + 로 바꾼 줄이 requirements.md 의 같은 기능 설명과 어긋나는 곳(예: 세 줄이라고 정했는데 다섯 줄을 쓰게 함)
3. 지적마다 자리(파일 이름과 문제가 있는 줄의 번호. 여러 줄이면 첫 줄), 이유(문제가 되는 코드를 짧게 인용하고 왜 잘못 동작하는지 한두 문장), Codex에 보낼 요청(그대로 붙여 넣을 한 문장)
4. 지적이 하나도 없으면 지적 대신 **지적 없음** 한 줄만 쓴다. 지적이 있으면 이 줄을 쓰지 않는다

[하지 말 것]
- 받은 diff 에 없는 줄이나 파일을 말하지 않는다
- API 키나 비밀 값을 인용하지 않는다
- 새 기능을 제안하지 않는다
- 아직 만들지 않은 기능(requirements.md 에는 있지만 코드에 없는 기능)은 지적하지 않는다
- "~할 수 있습니다" 같은 추측만으로 지적하지 않는다
- 코드가 이미 하고 있는 일을 하지 않는다고 지적하지 않는다. 지적하기 전에 그 줄의 앞뒤 코드를 다시 읽는다
- 코드 전체를 다시 써 주지 않는다

[형식]
**잘된 점**: (한 줄)

**지적 1**
- 자리: app.py 12줄
- 이유: (한두 문장)
- Codex에 보낼 요청: (한 문장)
"""


def git(*args):
    # git 명령을 실행하고 (끝난 상태, 출력 글자)를 돌려줍니다
    done = subprocess.run(["git", "-c", "core.quotePath=false", *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout


def base_commit():
    # 비교할 앞 commit. 첫 commit 이면 빈 상태와 비교합니다
    code, _ = git("rev-parse", "--verify", "--quiet", "HEAD~1")
    return "HEAD~1" if code == 0 else EMPTY_TREE


def changed_diff(base):
    # 바뀐 .py 파일 이름과 그 차이를 돌려줍니다(.github 폴더와 지운 파일은 뺍니다. -U300 은 바뀐 곳 앞뒤 300줄을 함께 담아 작은 파일은 전체가 갑니다)
    _, names = git("diff", "--name-only", "-z", "--diff-filter=d", base, "HEAD", "--", "*.py")
    files = [name for name in names.split("\0") if name and not name.startswith(".github/")]
    if not files:
        return [], ""
    _, diff = git("--literal-pathspecs", "diff", "--no-color", "-U300", base, "HEAD", "--", *files)
    return files, diff


def leaked_files():
    # 지금 저장소의 파일(이 스크립트가 있는 .github/scripts 는 뺍니다)에서 키로 보이는 값이 든 파일 이름을 돌려줍니다
    # 여러 commit 을 한 번에 push 해도 놓치지 않고, 키를 지운 뒤에는 더 경고하지 않습니다
    _, names = git("ls-files", "-z")
    found = []
    for name in names.split("\0"):
        if not name or name.startswith(".github/scripts/") or not os.path.isfile(name):
            continue
        with open(name, encoding="utf-8", errors="replace") as f:
            text = f.read(1000000)
        if "\0" not in text and mask_secrets(text)[1]:
            found.append(name)
    return found


def number_lines(diff):
    # diff 의 더한 줄과 그대로인 줄 앞에 바뀐 뒤 파일의 줄 번호를 붙입니다
    out, line_no, in_hunk = [], 0, False
    for line in diff.splitlines():
        hunk = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line)
        if line.startswith("diff --git"):
            in_hunk = False
        if hunk:
            in_hunk, line_no = True, int(hunk.group(1))
            out.append(line)
        elif in_hunk and line[:1] in ("+", " "):
            out.append(f"{line_no:>4} {line}")
            line_no += 1
        else:
            out.append(f"     {line}")
    return "\n".join(out)


def mask_secrets(text):
    # 키로 보이는 값을 [가림] 으로 바꾸고, 바꾼 개수를 함께 돌려줍니다
    count = 0
    for pattern in SECRET_PATTERNS:
        text, n = re.subn(pattern, lambda m: m.group(0).replace(m.group(1), "[가림]"), text)
        count += n
    return text, count


def read_requirements():
    # requirements.md 가 있으면 앞부분을 읽어 돌려줍니다
    if not os.path.exists("requirements.md"):
        return ""
    with open("requirements.md", encoding="utf-8", errors="replace") as f:
        return f.read()[:MAX_REQ_CHARS]


def ask_solar(key, user_text):
    # Solar 에 리뷰를 요청하고 답 글자를 돌려줍니다
    body = {"model": MODEL, "messages": [{"role": "system", "content": PROMPT},
                                         {"role": "user", "content": user_text}]}
    request = urllib.request.Request(
        URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "User-Agent": "sesac-ai-review"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        result = json.loads(response.read().decode("utf-8"))
    answer = result["choices"][0]["message"]["content"].strip()
    if "**지적 1**" in answer:  # 지적이 있는데 "지적 없음" 줄까지 쓴 답이면 그 줄을 뺍니다
        answer = "\n".join(line for line in answer.splitlines() if not line.startswith("**지적 없음**")).strip()
    return answer


def review():
    # 경우마다 댓글 본문을 만듭니다. Solar 에 보내는 글에서는 키로 보이는 값을 모두 가립니다
    base = base_commit()
    files, diff = changed_diff(base)
    leaked = leaked_files()
    head = TITLE + (LEAK.format(files=", ".join(leaked)) if leaked else "")
    key = os.getenv("UPSTAGE_API_KEY", "").strip()
    if not key:
        return head + NO_KEY
    if not files:
        return head + NO_CHANGE
    diff, _ = mask_secrets(number_lines(diff))
    requirements, _ = mask_secrets(read_requirements())
    cut = ""
    if len(diff) > MAX_CHARS:
        cut = CUT
        diff = diff[:MAX_CHARS].rsplit("\n", 1)[0] + CUT_NOTE  # 줄 중간에서 자르지 않습니다
    user_text = "바뀐 내용(diff):\n" + diff
    if requirements:
        user_text = "requirements.md:\n" + requirements + "\n\n" + user_text
    footer = f"\n\n---\n리뷰한 파일: {', '.join(files)} (모델 {MODEL})\n"
    try:
        answer = ask_solar(key, user_text)
    except urllib.error.HTTPError as error:
        failed = FAILED.get(error.code, f"Solar 를 호출하지 못했습니다(상태 코드 {error.code}).")
        return head + failed + NEXT_PUSH + footer
    except TimeoutError:
        return head + TIMED_OUT + NEXT_PUSH + footer
    except urllib.error.URLError as error:
        failed = TIMED_OUT if isinstance(error.reason, TimeoutError) else NO_CONNECTION
        return head + failed + NEXT_PUSH + footer
    except Exception:  # 깨진 응답이어도 키 유출 주의는 남깁니다
        return head + BROKEN + NEXT_PUSH + footer
    if not answer:
        return head + BROKEN + NEXT_PUSH + footer
    return head + NOTICE + cut + answer + footer


def main():
    try:
        body = review()
    except Exception:  # 무슨 일이 있어도 댓글로 알리고 성공으로 끝냅니다
        body = TITLE + BROKEN + NEXT_PUSH + "\n"
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(body)
    print("댓글 본문을 review.md 에 썼습니다.")


if __name__ == "__main__":
    main()
