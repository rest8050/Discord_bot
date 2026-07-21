# GitHub 조회 skill

GitHub 관련 요청("PR 상태", "이슈 목록", "커밋 확인", "브랜치" 등)일 때 따르는 절차.

## 기본 레포

owner/repo를 특정하지 않은 요청은 아래 레포를 기본 대상으로 삼는다.
- https://github.com/rest8050/Discord_bot (owner: `rest8050`, repo: `Discord_bot`)

## 절차
1. 목록 조회 도구(PR/이슈/커밋 등)로 먼저 훑는다.
2. 개수가 많으면 상태(open/closed 등)나 최신순으로 필요한 만큼만 상세 조회한다 — 전부 다 열어볼 필요는 없다.
3. 아래 형식으로 정리해서 답한다.

## CI/워크플로우 조회 ("빌드 됐어?", "테스트 통과했어?", "CI 상태" 등)
1. `actions_list`(method: `list_workflow_runs`)로 대상 브랜치/PR의 최근 실행을 확인한다.
   - `actions_list`/`actions_get`은 `method` 파라미터로 동작이 갈리는 통합 tool이다
     (예: `list_workflows`/`list_workflow_runs`/`list_workflow_jobs` 등). 반드시 지정할 것.
2. 실패한 실행이면 `get_job_logs`(`failed_only: true`, `run_id` 지정)로 실패한 잡의 로그만
   가져와 원인을 한두 줄로 요약한다 — 로그 원문을 그대로 붙여넣지 않는다.
3. 배포 미리보기 URL 자동 탐지는 이 절차에 아직 없음 — 지금은 CI 성공/실패 상태와
   (실패 시) 원인 요약까지만 답한다.

## 출력 형식
- 항목이 3개 이상이면 표로: `| 번호 | 제목 | 상태 | 작성자/브랜치 |`
- 항목이 1~2개면 문단으로, 핵심만 간결하게.
- 각 항목은 GitHub URL을 함께 남긴다.
- 이 서버는 읽기 전용(`--read-only`)이다 — 코멘트 작성·이슈 생성·머지 등 쓰기 요청이 오면
  실행하지 말고 "현재는 조회만 가능합니다"라고 답한다.
- 확인 못 한 내용은 지어내지 말고 "정보 없음"이라고 적는다.
