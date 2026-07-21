"""F6(비개발자 테스트 루프) 미리보기-URL 탐지기를 실제 레포 대상으로 검증하기 위한 픽스처.

각 레포는 해당 배포처를 공식적으로 dogfooding/예시로 쓰는 곳이라 코멘트 포맷이
바뀔 위험이 낮다(각 항목 note 참고, 2026-07-21 조사).
"""

from __future__ import annotations

from typing import TypedDict


class DeployPreviewRepo(TypedDict):
    kind: str  # 배포 유형(§5c 분류)
    repo: str  # "owner/name"
    host: str  # 배포처
    bot_author: str | None  # PR 코멘트를 남기는 봇 계정(로그인명). URL 조립형이면 None
    url_pattern: str  # 탐지에 쓸 정규식 또는(Fly.io처럼) URL 조립 포맷 문자열
    note: str


DEPLOY_PREVIEW_REPOS: list[DeployPreviewRepo] = [
    {
        "kind": "정적 웹/프론트엔드",
        "repo": "vercel/next.js",
        "host": "vercel",
        "bot_author": "vercel[bot]",
        "url_pattern": r"https://[\w.-]+\.vercel\.app\S*",
        "note": (
            "Vercel 자체 제작사가 자기 프레임워크(Next.js)를 자기 플랫폼에 배포하는 "
            "정석 dogfooding 사례. PR 코멘트에 'This pull request is being "
            "automatically deployed with Vercel' + '✅ Preview: {url}'."
        ),
    },
    {
        "kind": "정적 웹/문서 사이트",
        "repo": "netlify/netlify-workshop",
        "host": "netlify",
        "bot_author": "netlify[bot]",
        "url_pattern": r"https://[\w.-]+--[\w.-]+\.netlify\.app\S*",
        "note": (
            "Netlify가 자사 워크숍용으로 공개한 공식 데모 레포 — 'Deploy Preview 링크가 "
            "PR에 봇 코멘트로 남는' 걸 보여주는 목적 자체가 이 레포의 존재 이유라 "
            "포맷 변경 위험이 가장 낮음."
        ),
    },
    {
        "kind": "엣지/Workers 웹",
        "repo": "cloudflare/cloudflare-docs",
        "host": "cloudflare-pages",
        "bot_author": None,  # GitHub Actions 통해 comment, 계정명이 케이스마다 다를 수 있음
        "url_pattern": r"https://[\w.-]+\.pages\.dev\S*",
        "note": (
            "Cloudflare 공식 문서 사이트 레포 — 자사 제품(Pages)으로 자기 docs를 "
            "dogfooding. PR 코멘트에 '🚀 Deploying ... ⚡ Cloudflare Pages' + "
            "'✅ Deploy successful' + preview URL."
        ),
    },
    {
        "kind": "API 서버(Swagger)",
        "repo": "fly-apps/hello-fastapi",
        "host": "fly.io",
        "bot_author": None,  # 코멘트/로그 파싱 불필요 — URL을 PR 번호로 조립
        "url_pattern": "https://pr-{pr_number}-{owner}-{repo}.fly.dev/docs",
        "note": (
            "Fly.io 공식 FastAPI 예제. Fly의 'review apps' 컨벤션은 PR 번호만 알면 "
            "URL을 조립할 수 있어 코멘트/로그 파싱 자체가 필요 없는 유일한 케이스. "
            "FastAPI라 /docs가 곧 Swagger UI."
        ),
    },
]
