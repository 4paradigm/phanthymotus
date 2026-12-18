import asyncio
from contextlib import contextmanager
from importlib import import_module
from io import BytesIO
import json
import sqlite3
from unittest.mock import AsyncMock, Mock
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import auth
import chat_history
import collector
import config
import knowledge
import ros2_bridge
from api.knowledge import router
from knowledge import KnowledgeStore, MAX_BYTES


llm = import_module('event.llm')


@pytest.fixture
def decision_core(monkeypatch, tmp_path):
    layout = {}
    monkeypatch.setattr(config, "main", {"canvas_layout": layout})
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))

    def select(card_id):
        layout["cards"] = ([{"id": card_id, "mcpId": "agentcore", "toolName": "decision_core"}]
                           if card_id else [])
    return select


def test_dashboard_upload_replace_delete_and_scope(decision_core, monkeypatch):
    app = FastAPI()
    app.middleware("http")(auth.auth_middleware)
    app.include_router(router, prefix="/api")
    monkeypatch.setattr(auth, "_auth_enabled", True)
    monkeypatch.setattr(auth, "_token", "dashboard-test-token")
    decision_core(None)
    with TestClient(app) as client:
        path = "/api/knowledge"
        assert client.get(path).status_code == 401
        client.headers["Authorization"] = "Bearer dashboard-test-token"
        assert client.get(path).json()["scope"] is None

        decision_core("repair")
        original = client.post(path + "/documents", params={"scope": "repair", "name": "手册.md"},
                               content="# FAQ\n\n过热时先关闭电源。\n\nBattery: charge to 80%.".encode())
        assert original.status_code == 201
        identity = original.json()["document_id"]
        preview_path = path + "/documents/" + identity
        preview = client.get(preview_path, params={"scope": "repair"})
        assert preview.status_code == 200
        assert preview.headers["cache-control"] == "private, no-store"
        assert preview.json()["has_original"]
        assert preview.json()["passages"][1]["excerpt"] == "过热时先关闭电源。"
        raw = client.get(preview_path + "/original", params={"scope": "repair"})
        assert raw.status_code == 200
        assert raw.content == "# FAQ\n\n过热时先关闭电源。\n\nBattery: charge to 80%.".encode()
        assert raw.headers["x-content-type-options"] == "nosniff"
        assert "filename*=UTF-8''%E6%89%8B%E5%86%8C.md" in raw.headers["content-disposition"]
        assert client.get(path).json()["documents"][0]["source"] == "手册.md"
        assert not KnowledgeStore("repair").search("过热")["ok"]
        assert client.put(path + "/settings", params={"scope": "repair"},
                          json={"enabled": True}).status_code == 200
        assert KnowledgeStore("repair").search("过热")["results"][0]["start_line"] == 3
        assert KnowledgeStore("repair").search("battery")["results"][0]["start_line"] == 5

        for name, content, expected in (
            ("../x.md", b"must stay in dashboard", 400),
            ("handbook.pdf", b"not a manual", 400),
            ("手册.md", b"\xff", 400),
            ("large.txt", b"x" * (MAX_BYTES + 1), 413),
        ):
            response = client.post(path + "/documents", params={"scope": "repair", "name": name},
                                   content=content)
            assert response.status_code == expected
        assert KnowledgeStore("repair").search("battery")["found"]

        decision_core("front-desk")
        layout = client.get(path).json()
        assert (layout["scope"], layout["enabled"], layout["documents"]) == ("front-desk", False, [])
        assert layout["archives"][0]["documents"] == ["手册.md"]
        delete = path + "/documents/" + identity
        assert client.delete(delete, params={"scope": "repair"}).status_code == 409
        assert client.delete(delete, params={"scope": "front-desk"}).status_code == 404
        assert client.get(preview_path, params={"scope": "repair"}).status_code == 409
        assert client.get(preview_path, params={"scope": "front-desk"}).status_code == 404
        assert client.get(preview_path + "/original", params={"scope": "repair"}).status_code == 409

        decision_core("repair")
        replaced = client.post(path + "/documents", params={"scope": "repair", "name": "手册.md"},
                               content=b"Replacement procedure")
        assert replaced.status_code == 201 and replaced.json()["replaced"]
        assert not KnowledgeStore("repair").search("battery")["found"]
        assert client.delete(delete, params={"scope": "repair"}).status_code == 404
        assert client.get(preview_path + "/original", params={"scope": "repair"}).status_code == 404
        new_id = replaced.json()["document_id"]
        assert client.delete(path + "/documents/" + new_id, params={"scope": "repair"}).status_code == 200
        assert client.get(path).json()["documents"] == []
        assert client.get(path + f"/documents/{new_id}/original", params={"scope": "repair"}).status_code == 404
        assert not KnowledgeStore("repair").search("replacement")["found"]


async def test_second_core_owns_its_documents_and_wired_input(decision_core):
    decision_core("first")
    layout = config.main["canvas_layout"]
    layout["cards"].extend([
        {"id": "second", "mcpId": "agentcore", "toolName": "decision_core"},
        {"id": "input", "mcpId": "agentcore", "toolName": "remote_message"},
    ])
    link = {"fromCardId": "input", "toCardId": "second", "fromTopic": "/remote_control/message"}
    layout["connections"] = [link]
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        path = "/knowledge"
        params = {"scope": "second"}
        assert client.get(path, params=params).json()["scope"] == "second"
        assert client.get(path, params={"scope": "input"}).status_code == 409
        assert client.get(path).json()["scope"] is None
        result = client.post(path + "/documents", params={**params, "name": "hotel.txt"}, content=b"hotel")
        assert result.status_code == 201
        assert client.put(path + "/settings", params=params, json={"enabled": True}).is_success
        assert client.get(path, params={"scope": "first"}).json() == {
            "scope": "first", "enabled": False, "documents": [],
        }
        sources = (collector.WEB_MESSAGE_SOURCE,)
        tools = await llm._knowledge_tools(sources)
        lookup = tools["search_knowledge"]["object"]
        assert (await lookup("hotel"))["found"]
        assert not await llm._knowledge_tools((*sources, "dds:/unwired"))
        layout["connections"].append({**link, "toCardId": "first"})
        assert not await llm._knowledge_tools(sources)
        assert not (await lookup("hotel"))["ok"]
        url = path + "/documents/" + result.json()["document_id"]
        assert client.delete(url, params={"scope": "first"}).status_code == 404
        assert client.delete(url, params=params).is_success


def test_can_restore_detached_library_without_overwriting_active_data(decision_core):
    decision_core("old")
    source = KnowledgeStore("old")
    data = "早餐从早上七点开始".encode()
    doc = source.ingest("手册.txt", data)
    source.set_enabled(True)
    layout = config.main["canvas_layout"]
    old = layout["cards"][0]
    decision_core("new")
    layout["cards"].append(old)
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        path = "/knowledge"
        params = {"scope": "new"}
        restore = {"archive": source._db.stem}
        assert "archives" not in client.get(path, params=params).json()
        assert client.post(path + "/restore", params=params, json=restore).status_code == 409
        decision_core("new")
        entries = client.get(path, params=params).json()["archives"]
        assert [(x["id"], x["documents"]) for x in entries] == [(source._db.stem, ["手册.txt"])]
        assert client.post(path + "/restore", params=params, json=restore).json() == {"restored": True}
        assert client.post(path + "/restore", params=params, json=restore).status_code == 400
        assert client.get(path + "/documents/" + doc["document_id"] + "/original",
                          params=params).content == data
        assert KnowledgeStore("new").search("早餐")["found"]
        assert source.original(doc["document_id"]) == ("手册.txt", data)


def test_restore_rolls_back_if_archive_card_is_reconnected(decision_core, monkeypatch):
    decision_core("old")
    source = KnowledgeStore("old")
    source.ingest("hotel.txt", b"Hotel handbook")
    layout = config.main["canvas_layout"]
    old = layout["cards"][0]
    decision_core("new")

    @contextmanager
    def reconnected():
        layout["cards"].append(old)
        yield layout

    monkeypatch.setattr(config, "canvas_snapshot", reconnected)
    target = KnowledgeStore("new")
    with pytest.raises(knowledge.StaleScope, match="重新关联"):
        target.restore(source._db.stem)
    assert not target.status()["documents"]


def test_switch_before_worker_rejects_settings(decision_core, monkeypatch):
    decision_core("first")

    async def delayed(operation):
        decision_core("second")
        return operation()

    monkeypatch.setattr("api.knowledge.run_in_threadpool", delayed)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        result = client.put("/knowledge/settings?scope=first", json={"enabled": True})
        assert result.status_code == 409
    assert not KnowledgeStore("first").enabled()


def test_switch_during_indexing_rolls_back(decision_core, monkeypatch):
    decision_core("first")
    passages = knowledge._document_passages

    def switch(*args):
        yield from passages(*args)
        decision_core("second")

    monkeypatch.setattr(knowledge, "_document_passages", switch)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        result = client.post("/knowledge/documents", params={"scope": "first", "name": "a.txt"},
                             content=b"secret")
        assert result.status_code == 409
    decision_core("first")
    assert not KnowledgeStore("first").status()["documents"]


def test_original_quota_accounts_for_replacement_and_rollback(decision_core, monkeypatch):
    decision_core("hotel")
    monkeypatch.setattr(knowledge, "MAX_ORIGINAL_BYTES", 8)
    store = KnowledgeStore("hotel")
    store.ingest("a.txt", b"room")
    item = store.ingest("b.txt", b"desk")
    store.ingest("b.txt", b"desk")
    with pytest.raises(ValueError, match="容量"):
        store.ingest("b.txt", b"lobby")
    assert store.original(item["document_id"]) == ("b.txt", b"desk")
    store.set_enabled(True)
    assert store.search("desk")["found"]
    store.ingest("b.txt", b"bar")
    store.ingest("c.txt", b"x")


async def test_model_can_only_search_enabled_active_library(decision_core):
    decision_core("repair")
    store = KnowledgeStore("repair")
    assert not await llm._knowledge_tools()
    store.set_enabled(True)
    assert not await llm._knowledge_tools()
    store.ingest("维修手册.md", "遇到过热请等待冷却。".encode())
    tools = await llm._knowledge_tools()
    assert list(tools) == ["search_knowledge"]
    search = tools["search_knowledge"]
    assert search["schema"]["parameters"]["required"] == ["query"]
    assert set(search["schema"]["parameters"]["properties"]) == {"query", "top_k"}
    call = search["object"]
    assert (await call("过热"))["results"][0]["source"] == "维修手册.md"
    assert not (await call("键盘"))["found"]

    decision_core("different-core")
    assert not await llm._knowledge_tools()
    assert not (await call("过热"))["ok"]
    decision_core("repair")
    store.set_enabled(False)
    assert not await llm._knowledge_tools()
    assert not (await call("过热"))["ok"]


def _pdf(*texts):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({
                    NameObject("/F1"): DictionaryObject({
                        NameObject("/Type"): NameObject("/Font"),
                        NameObject("/Subtype"): NameObject("/Type1"),
                        NameObject("/BaseFont"): NameObject("/Helvetica"),
                    })
                })
            })
            content = DecodedStreamObject()
            content.set_data(f"BT /F1 12 Tf 24 700 Td ({text}) Tj ET".encode("ascii"))
            page.replace_contents(content)

    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _docx():
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", """
          <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
            <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
            <Override PartName="/word/document.xml"
              ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
          </Types>""")
        archive.writestr("_rels/.rels", """
          <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
            <Relationship Id="rId1" Target="word/document.xml"
              Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"/>
          </Relationships>""")
        archive.writestr("word/document.xml", """
          <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body>
              <w:p><w:r><w:t>维修指南</w:t></w:r></w:p>
              <w:p/>
              <w:tbl><w:tr><w:tc><w:p>
                <w:r><w:t>环境温</w:t></w:r><w:r><w:t>度超过上限后停止运行。</w:t></w:r>
              </w:p></w:tc></w:tr></w:tbl>
            </w:body>
          </w:document>""")
    return output.getvalue()


def test_pdf_and_word_upload_return_source_locations(decision_core):
    decision_core("formats")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    with TestClient(app) as client:
        path = "/api/knowledge"
        scope = {"scope": "formats"}
        for name, payload in (("manual.PDF", _pdf("Introduction", "Hydraulic pressure sensor")),
                              ("设备维修.docx", _docx())):
            uploaded = client.post(path + "/documents", params={**scope, "name": name}, content=payload)
            assert uploaded.status_code == 201, uploaded.text
        assert client.put(path + "/settings", params=scope, json={"enabled": True}).status_code == 200
        store = KnowledgeStore("formats")
        hit = store.search("hydraulic")["results"][0]
        assert (hit["source"], hit["page"], hit["excerpt"]) == (
            "manual.PDF", 2, "Hydraulic pressure sensor",
        )
        hit = store.search("环境温度")["results"][0]
        assert (hit["source"], hit["start_paragraph"], hit["end_paragraph"], hit["excerpt"]) == (
            "设备维修.docx", 3, 3, "环境温度超过上限后停止运行。",
        )
        assert client.delete(path + "/documents/" + hit["document_id"], params=scope).status_code == 200
        assert not store.search("环境温度")["found"]

        blank = client.post(path + "/documents", params={**scope, "name": "manual.PDF"}, content=_pdf(""))
        assert blank.status_code == 400 and "OCR" in blank.json()["detail"]
        assert store.search("hydraulic")["found"]
        legacy = client.post(path + "/documents", params={**scope, "name": "old.doc"}, content=b"x")
        assert legacy.status_code == 400 and "另存为" in legacy.json()["detail"]


def test_existing_text_index_is_upgraded_with_line_references(decision_core):
    decision_core("upgrade")
    original = KnowledgeStore("upgrade")
    original._db.parent.mkdir(parents=True)
    db = sqlite3.connect(original._db)
    try:
        with db:
            db.execute("""CREATE VIRTUAL TABLE passages USING fts5(
                terms, document_id UNINDEXED, source UNINDEXED, start_line UNINDEXED,
                end_line UNINDEXED, excerpt UNINDEXED
            )""")
            db.execute("INSERT INTO passages VALUES ('battery', 'old', 'guide.md', 2, 3, 'Battery care')")
            db.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value INTEGER NOT NULL)")
            db.execute("INSERT INTO settings VALUES ('enabled', 1)")
    finally:
        db.close()

    hit = original.search("battery")["results"][0]
    assert hit == {
        "document_id": "old", "source": "guide.md", "start_line": 2, "end_line": 3,
        "excerpt": "Battery care",
    }
    original.ingest("new.pdf", _pdf("Hydraulic sensor"))
    assert original.search("battery")["found"]
    assert original.search("hydraulic")["results"][0]["page"] == 1


def test_preview_pagination_and_original_backfill(decision_core):
    decision_core("existing-format")
    store = KnowledgeStore("existing-format")
    content = b"\n\n".join(f"Section {i}".encode() for i in range(44))
    item = store.ingest("manual.md", content)
    identity = item["document_id"]

    # Simulate a database deployed before original documents were retained.
    with sqlite3.connect(store._db) as db:
        db.execute("DROP TABLE originals")
        db.execute("PRAGMA user_version=1")

    first = store.preview(identity)
    assert first["offset"] == 0 and first["has_more"] and not first["has_original"]
    assert first["passages"][0]["excerpt"] == "Section 0"
    next_page = store.preview(identity, first["page_size"])
    assert not next_page["has_more"]
    assert next_page["passages"][-1]["excerpt"] == "Section 43"
    assert store.original(identity) is None

    repeated = store.ingest("manual.md", content)
    assert repeated == item
    assert len(store.status()["documents"]) == 1
    assert store.preview(identity)["has_original"]
    assert store.original(identity) == ("manual.md", content)


def test_private_turns_are_not_shared_or_restored(decision_core):
    agent = llm.Event()
    trigger = {"source": "collector", "text": "question"}
    regular = [{"role": "user", "content": "ordinary question"}]
    legacy = [{"role": "user", "content": "breakfast", "_web_scope": "first"}]
    retrieved = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "search_knowledge"}}]},
        {"role": "tool", "content": "private excerpt"},
    ]
    agent._current_turn = list(regular)
    agent._save_current_turn(trigger)
    agent._current_index = None
    agent._current_turn = list(regular)
    agent._flush_current_turn(trigger)
    agent._current_turn.extend(retrieved)
    agent._flush_current_turn(trigger)
    agent._save_current_turn(trigger)
    assert agent._turns == [regular]
    assert chat_history.get_last_session_turns()["turns"] == [regular]
    chat_history.save_turn(agent._session_id, 1, legacy)
    chat_history.save_turn(agent._session_id, 2, retrieved)
    restored = chat_history.get_last_session_turns()
    assert restored["turns"] == [regular] and restored["indexes"] == [0]
    assert restored["next_index"] == 3


@pytest.fixture
def web_agent(decision_core, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    decision_core("hotel")
    agent = llm.Event()
    generate = AsyncMock()
    activity = AsyncMock()
    publish = Mock()
    monkeypatch.setattr(llm.client, "call", generate)
    monkeypatch.setattr(llm, "push_event", activity)
    monkeypatch.setattr(ros2_bridge, "publish", publish)

    async def ask(question):
        event = {"source": collector.WEB_MESSAGE_SOURCE, "text": json.dumps({"text": question}), "ts": 1}
        monkeypatch.setattr(collector, "_output", asyncio.Queue())
        assert await collector._queue_web_question(event, question)
        trigger = await collector.next_trigger()
        agent._current_turn = []
        publish.reset_mock()
        activity.reset_mock()
        await agent._one_turn(trigger)
        agent._save_current_turn(trigger)
        publish.assert_called_once()
        topic, data = publish.call_args.args
        frame = json.loads(data)
        assert topic == "/decision_core" and frame["source"] == event["source"]
        assert frame["decisions"] == []
        events = [call.args[0] for call in activity.await_args_list]
        assert not any(e["type"] in ("agent_thought", "llm_retry") for e in events)
        assert all(call.kwargs["retry"] is False for call in generate.await_args_list)
        return frame["text"], [e["payload"]["tool"] for e in events if e["type"] == "mcp_call"]

    return agent, generate, ask


async def test_web_system_prefix_is_stable(web_agent, monkeypatch, tmp_path):
    _, generate, ask = web_agent
    identity = tmp_path / "resource/memory/identity.md"
    identity.parent.mkdir(parents=True)
    identity.write_text("测试酒店助手", encoding="utf-8")
    now = "2026-12-16T10:01:00"
    monkeypatch.setattr(llm.prompt_mod, "format_ts", lambda *args, **kwargs: now)
    generate.return_value = {"role": "assistant", "content": "你好。"}

    await ask("你好")
    first = generate.await_args.kwargs["message_list"]
    now = "2026-12-16T10:04:00"
    await ask("现在几点？")
    second = generate.await_args.kwargs["message_list"]
    assert first[0] == second[0]
    assert "测试酒店助手" in first[0]["content"] and "数据" in first[0]["content"]
    assert "长期记忆" not in first[0]["content"] and "2026-12-16" not in first[0]["content"]
    assert json.loads(first[-1]["content"])["当前时间"] == "2026-12-16T10:01:00"
    assert json.loads(second[-1]["content"])["当前时间"] == now
    assert generate.await_args.kwargs["log_content"] is False


async def test_web_context_is_private_and_scoped(web_agent):
    agent, generate, ask = web_agent
    KnowledgeStore("hotel").set_enabled(True)
    agent._turns = [[{"role": "user", "content": "ordinary context"}]]
    agent._sys_tools = {name: {"schema": {"name": name}} for name in
                        ("search_history", "raw_input_info", "memory_recall", "finish")}
    generate.return_value = {"role": "assistant", "content": "hotel answer"}
    await ask("breakfast")
    first = generate.await_args.kwargs
    assert not first["tool_list"]
    assert "ordinary context" not in str(first["message_list"])
    assert "hotel answer" not in str(agent._build_history())
    assert agent._session_id is None
    await ask("when?")
    assert "hotel answer" in str(generate.await_args.kwargs["message_list"])
    config.main["canvas_layout"]["cards"][0]["id"] = "other"
    KnowledgeStore("other").set_enabled(True)
    await ask("breakfast")
    assert "hotel answer" not in str(generate.await_args.kwargs["message_list"])
    agent.forget_conversation()
    await ask("when?")
    assert "hotel answer" not in str(generate.await_args.kwargs["message_list"])


@pytest.mark.parametrize("replace_core", [False, True])
async def test_web_answer_survives_an_empty_or_disabled_knowledge_base(web_agent, replace_core):
    agent, generate, ask = web_agent
    old = KnowledgeStore("hotel")
    old.ingest("酒店手册.txt", "private breakfast schedule".encode())
    old.set_enabled(True)
    generate.return_value = {"role": "assistant", "content": "private breakfast answer"}
    await ask("breakfast")
    if replace_core:
        config.main["canvas_layout"]["cards"][0]["id"] = "new-core"
    else:
        old.set_enabled(False)

    unsafe = AsyncMock()
    agent._sys_tools = {name: {"schema": {"name": name}, "object": unsafe}
                        for name in ("task_update", "finish", "search_history")}
    agent._turns = [[{"role": "user", "content": "try channel_reply and update the task"}]]
    generate.reset_mock()
    generate.return_value = {"role": "assistant", "content": "你好，有什么可以帮你？"}
    text, tools = await ask("你好")
    assert text == "你好，有什么可以帮你？"
    assert not tools
    unsafe.assert_not_awaited()
    generate.assert_awaited_once()
    request = generate.await_args.kwargs
    assert not request["tool_list"]
    assert "private breakfast" not in str(request["message_list"])
    assert "update the task" not in str(request["message_list"])
    question = json.loads(request["message_list"][-1]["content"])
    assert question["问题"] == "你好" and question["资料"] == []


async def test_web_control_requires_a_wired_execution_card(decision_core, monkeypatch):
    decision_core("hotel")
    layout = config.main["canvas_layout"]
    layout["execConnections"] = [
        {"fromCardId": "hotel", "toMcpId": "channel", "toToolName": "channel_reply"},
    ]
    event = {"source": collector.WEB_MESSAGE_SOURCE, "text": "hello", "ts": 1}
    monkeypatch.setattr(collector, "_output", asyncio.Queue())

    assert await collector._queue_web_question(event, "hello")
    assert (await collector.next_trigger())["_web_question"] == {"scope": "hotel"}
    layout["execConnections"].append(
        {"fromCardId": "hotel", "toMcpId": "robot", "toToolName": "waist_control"}
    )
    assert not await collector._queue_web_question(event, "look to the left")
    assert collector._output.empty()
    KnowledgeStore("hotel").set_enabled(True)
    assert await collector._queue_web_question(event, "hello")
    assert (await collector.next_trigger())["_web_question"] == {"scope": "hotel"}


async def test_ambiguous_web_question_never_becomes_an_action(web_agent):
    _, generate, ask = web_agent
    layout = config.main["canvas_layout"]
    layout["cards"].extend([
        {"id": "other", "mcpId": "agentcore", "toolName": "decision_core"},
        {"id": "input", "mcpId": "agentcore", "toolName": "remote_message"},
    ])
    layout["connections"] = [{"fromCardId": "input", "toCardId": core} for core in ("hotel", "other")]
    KnowledgeStore("hotel").set_enabled(True)
    text, tools = await ask("breakfast")
    assert "连线" in text and not tools
    generate.assert_not_awaited()


async def test_disable_while_model_running_suppresses_answer(web_agent):
    agent, generate, ask = web_agent
    store = KnowledgeStore("hotel")
    store.set_enabled(True)

    async def disable(**kwargs):
        store.set_enabled(False)
        return {"role": "assistant", "content": "stale answer"}

    generate.side_effect = disable
    text, _ = await ask("breakfast")
    assert "已停用" in text and "stale answer" not in text
    assert not agent._build_history()


async def test_rejected_tool_cannot_publish_plans_or_trigger_retries(web_agent):
    _, generate, ask = web_agent
    KnowledgeStore("hotel").set_enabled(True)
    generate.return_value = {
        "role": "assistant", "content": "正在重试",
        "tool_calls": [{"id": "1", "function": {"name": "task_create", "arguments": "{}"}}],
    }
    text, tools = await ask("早餐")
    assert text == "暂时无法生成回答。" and tools == ["search_knowledge"]
    generate.assert_awaited_once()


async def test_web_knowledge_propagates_unexpected_failures(web_agent):
    _, generate, ask = web_agent
    KnowledgeStore("hotel").set_enabled(True)
    generate.side_effect = AssertionError("unexpected failure")
    with pytest.raises(AssertionError, match="unexpected failure"):
        await ask("早餐")


@pytest.mark.parametrize("outcome", ["answer", "failure", "no_match"])
async def test_web_knowledge_publishes_text_in_one_pass(web_agent, outcome):
    agent, generate, ask = web_agent
    store = KnowledgeStore("hotel")
    excerpt = "行李寄存可在一楼礼宾台办理。当日 22:00 前凭证取回。失物自登记起保存 30 天。"
    store.ingest("酒店服务手册.txt", excerpt.encode())
    question = "hydraulic" if outcome == "no_match" else "行李寄存与失物招领"
    store.set_enabled(True)
    assert not await collector._queue_web_question({"source": "dds:/channel/request/test"}, question)
    agent._sys_tools = {"WebSearch": {"schema": {"name": "WebSearch"}}}
    answer = "Hydraulic 的意思是液压的。" if outcome == "no_match" else "失物保存 30 天。"
    if outcome == "failure":
        generate.side_effect = ConnectionError("endpoint unavailable")
    else:
        generate.return_value = {"role": "assistant", "content": answer}

    text, tools = await ask(question)
    assert text == ("暂时无法生成回答。" if outcome == "failure" else answer)
    assert tools == ["search_knowledge"]
    generate.assert_awaited_once()
    request = generate.await_args.kwargs
    assert request["tool_list"] == []
    expected = [] if outcome == "no_match" else [excerpt]
    payload = json.loads(request["message_list"][-1]["content"])
    assert payload["问题"] == question and payload["资料"] == expected


@pytest.mark.parametrize("index_state", ["empty", "unavailable", "partial", "search_failure"])
async def test_web_agent_can_query_after_retrieval(web_agent, monkeypatch, index_state):
    agent, generate, ask = web_agent
    store = KnowledgeStore("hotel")
    store.set_enabled(True)
    if index_state == "unavailable":
        monkeypatch.setattr(KnowledgeStore, "search", Mock(side_effect=sqlite3.OperationalError()))
    elif index_state == "partial":
        store.ingest("手册.txt", "酒店今天供应早餐。".encode())
    config.main["desktop_tools"] = {"search": {"type": "baidu_search"}}
    question = "上海今天的天气怎么样？"
    search = AsyncMock(return_value="上海今天晴")
    if index_state == "search_failure":
        search.side_effect = TimeoutError
    agent._sys_tools = {
        name: {"schema": {"name": name}, "object": search}
        for name in ["WebSearch", "task_create", "schedule_create", "finish"]
    }
    calls = [
        {"id": name, "type": "function", "function": {
            "name": name, "arguments": json.dumps({"query": "上海天气"})}}
        for name in ["task_create", "mcp__channel__channel_reply", "WebSearch"]
    ]
    expected = "暂时无法确认上海的天气。" if index_state == "search_failure" else "上海今天晴。"
    generate.side_effect = [
        {"role": "assistant", "content": "正在查询", "tool_calls": calls},
        {"role": "assistant", "content": expected},
    ]
    text, tools = await ask(question)
    assert tools == ["search_knowledge", "WebSearch"]
    search.assert_awaited_once_with(query="上海天气")
    first, final = generate.await_args_list
    assert first.kwargs["tool_list"] == [{"type": "function", "function": {"name": "WebSearch"}}]
    assert final.kwargs["tool_list"] == []
    result = final.kwargs["message_list"][-1]["content"]
    assert ("查询暂不可用" if index_state == "search_failure" else "上海今天晴") in result
    assert text == expected
    assert not agent._build_history()
