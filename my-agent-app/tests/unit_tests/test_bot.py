from bot import _chunk, _strip_mention


def test_chunk_splits_on_newline_boundary():
    text = "a" * 10 + "\n" + "b" * 10
    chunks = _chunk(text, limit=15)
    assert chunks == ["a" * 10, "b" * 10]
    assert all(len(c) <= 15 for c in chunks)


def test_chunk_hard_cuts_when_no_newline():
    text = "a" * 30
    chunks = _chunk(text, limit=10)
    assert chunks == ["a" * 10, "a" * 10, "a" * 10]


def test_chunk_empty_text_returns_placeholder():
    assert _chunk("") == ["(빈 응답)"]


def test_strip_mention_removes_user_and_role_mentions():
    content = "<@123> <@!123> <@&456> 안녕"
    assert _strip_mention(content, bot_user_id=123, role_ids={456}) == "   안녕"
