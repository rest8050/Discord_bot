"""LangGraph 에이전트를 Discord 봇으로 노출하는 진입점.

구조 (mcp/server.py와 같은 원칙: 이벤트 루프를 절대 막지 않는다):
- discord.py 자체가 asyncio 이벤트 루프 위에서 돈다.
- 에이전트 호출은 graph.ainvoke(비동기)라 루프를 막지 않는다.
- 에이전트 로직이 바뀌어도 run_agent() 하나만 고치면 된다 (swap point).
- 동시 실행은 세마포어로 제한하고, 개별 실행에는 타임아웃을 건다.

주의: 그래프 노드 안에서 무거운 동기 작업(예: rag 인덱스 빌드)을 하면
Discord 이벤트 루프가 통째로 멈춘다. 노드 쪽에서 asyncio.to_thread로 감쌀 것.

실행:
    uv run python bot.py

필요 환경 변수 (.env):
    DISCORD_BOT_TOKEN=<Discord Developer Portal에서 발급한 봇 토큰>
    (Developer Portal에서 MESSAGE CONTENT INTENT를 켜야 한다)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re

import discord
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent.graph import checkpointed_graph as graph

from agent.mcp_manager import plugin_manager

logger = logging.getLogger("discord_bot")

_DISCORD_LIMIT = 2000  # Discord 메시지 최대 길이
_AGENT_TIMEOUT_SEC = 120  # 에이전트 응답 대기 한도
_MAX_CONCURRENT_RUNS = 4  # 동시에 돌릴 에이전트 실행 수 제한

_run_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_RUNS)


async def run_agent(user_message: str, *, channel_id: int, user_id: int) -> str:
    """에이전트 교체 지점(swap point): Discord 메시지 -> 에이전트 응답 텍스트.

    그래프는 messages 기반 ReAct 에이전트다. 입력은 HumanMessage 하나,
    출력은 루프가 끝난 뒤의 마지막 메시지(최종 AI 응답) 텍스트다.
    channel_id를 thread_id로 써서 체크포인터(InMemorySaver)가 채널별 대화
    히스토리를 누적한다 — 봇 프로세스가 살아있는 동안만 유지된다.
    """
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={
            "recursion_limit": 10,  # 도구 루프 폭주 방지 안전장치
            "configurable": {"thread_id": f"discord:{channel_id}"},
        },
        context={"my_configurable_param": f"discord:{channel_id}"},
    )
    return str(result["messages"][-1].text or "(빈 응답)")


def _strip_mention(content: str, bot_user_id: int, role_ids: set[int]) -> str:
    """봇을 가리키는 멘션을 제거한다.

    유저 멘션(<@id>, <@!id>)과, 봇에게 부여된 역할 멘션(<@&role_id>)을 모두 지운다.
    봇을 초대하면 Discord가 같은 이름의 봇 역할을 자동 생성하는데, 사용자가
    자동완성에서 유저 대신 역할을 고르는 경우가 흔하기 때문이다.
    """
    content = re.sub(rf"<@!?{bot_user_id}>", "", content)
    for rid in role_ids:
        content = content.replace(f"<@&{rid}>", "")
    return content


def _chunk(text: str, limit: int = _DISCORD_LIMIT) -> list[str]:
    """Discord 메시지 길이 제한에 맞춰 텍스트를 나눈다(가능하면 줄바꿈 경계)."""
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks or ["(빈 응답)"]


class AgentBot(discord.Client):
    """멘션 또는 DM에 반응해 LangGraph 에이전트를 실행하는 봇."""

    async def setup_hook(self) -> None:
        """봇 구동 시 백그라운드로 MCP 서버 세션들을 초기화합니다."""
        logger.info("Initializing MCP plugins...")
        await plugin_manager.initialize()
        logger.info("MCP plugins initialized successfully.")

    async def close(self) -> None:
        """봇 종료 시 MCP 세션들을 정리합니다."""
        logger.info("Closing MCP plugins...")
        await plugin_manager.close()
        await super().close()

    async def on_ready(self) -> None:
        """로그인 완료 로그를 남긴다."""
        logger.info("로그인 완료: %s (id=%s)", self.user, self.user.id)


    async def on_message(self, message: discord.Message) -> None:
        """DM이거나 봇이 멘션된 메시지에만 에이전트로 응답한다."""
        if message.author.bot or self.user is None:
            return

        is_dm = message.guild is None

        # 봇 유저 직접 멘션(<@id>) 또는 봇에게 부여된 역할 멘션(<@&role_id>)을 모두 인정한다.
        # 봇 초대 시 자동 생성되는 동명의 역할을 사용자가 대신 멘션하는 경우가 흔하다.
        bot_role_ids: set[int] = set()
        if message.guild is not None and message.guild.me is not None:
            bot_role_ids = {r.id for r in message.guild.me.roles}
        mentioned = self.user in message.mentions or any(
            r.id in bot_role_ids for r in message.role_mentions
        )

        if not (is_dm or mentioned):
            return

        content = _strip_mention(message.content, self.user.id, bot_role_ids).strip()
        if not content:
            await message.reply("질문을 함께 적어 주세요. 예: `@봇 RAG가 뭐야?`")
            return

        # 세마포어: 동시 실행 폭주 방지 / typing(): 처리 중임을 사용자에게 표시
        async with _run_semaphore, message.channel.typing():
            try:
                answer = await asyncio.wait_for(
                    run_agent(
                        content,
                        channel_id=message.channel.id,
                        user_id=message.author.id,
                    ),
                    timeout=_AGENT_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                answer = f"에이전트 응답이 {_AGENT_TIMEOUT_SEC}초를 초과했습니다. 다시 시도해 주세요."
            except Exception:
                logger.exception("에이전트 실행 실패 (channel=%s)", message.channel.id)
                answer = "에이전트 실행 중 오류가 발생했습니다. 로그를 확인해 주세요."

        chunks = _chunk(answer)
        await message.reply(chunks[0], mention_author=False)
        for chunk in chunks[1:]:
            await message.channel.send(chunk)


def main() -> None:
    """환경 변수를 읽고 봇을 기동한다."""
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    token = os.environ.get("DISCORD_BOT_TOKEN")
    if not token:
        raise SystemExit("DISCORD_BOT_TOKEN 환경 변수(.env)가 필요합니다.")

    intents = discord.Intents.default()
    intents.message_content = True  # 메시지 본문 읽기 (포털에서 인텐트 활성화 필요)

    AgentBot(intents=intents).run(token, log_handler=None)


if __name__ == "__main__":
    main()
