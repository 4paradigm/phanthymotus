import asyncio
from importlib import import_module
from io import BytesIO
import json
import sqlite3
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import auth
import collector
import config
import ros2_bridge
from api.knowledge import router
from event.llm import _knowledge_tools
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
        assert client.get(path).json() == {"scope": "front-desk", "enabled": False, "documents": []}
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


async def test_model_can_only_search_enabled_active_library(decision_core):
    decision_core("repair")
    store = KnowledgeStore("repair")
    assert not await _knowledge_tools()
    store.set_enabled(True)
    assert not await _knowledge_tools()
    store.ingest("维修手册.md", "遇到过热请等待冷却。".encode())
    tools = await _knowledge_tools()
    assert list(tools) == ["search_knowledge"]
    search = tools["search_knowledge"]
    assert search["schema"]["parameters"]["required"] == ["query"]
    assert set(search["schema"]["parameters"]["properties"]) == {"query", "top_k"}
    call = search["object"]
    assert (await call("过热"))["results"][0]["source"] == "维修手册.md"
    assert not (await call("键盘"))["found"]

    decision_core("different-core")
    assert not await _knowledge_tools()
    assert not (await call("过热"))["ok"]
    decision_core("repair")
    store.set_enabled(False)
    assert not await _knowledge_tools()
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


@pytest.mark.parametrize("model_outcome", ["answer", "failure", "no_match"])
async def test_web_knowledge_publishes_text_in_one_pass(decision_core, monkeypatch, tmp_path, model_outcome):
    monkeypatch.chdir(tmp_path)
    scope = "hotel"
    decision_core(scope)
    store = KnowledgeStore(scope)
    excerpt = "行李寄存可在一楼礼宾台办理。当日 22:00 前凭证取回。失物自登记起保存 30 天。"
    store.ingest("酒店服务手册.txt", excerpt.encode())
    source = collector.WEB_MESSAGE_SOURCE
    question = "行李寄存与失物招领" if model_outcome != "no_match" else "hydraulic"
    web_event = {"source": source, "text": json.dumps({"text": question}), "ts": 1}
    monkeypatch.setattr(collector, "_output", asyncio.Queue())
    assert not await collector._queue_web_knowledge(web_event, question)
    store.set_enabled(True)
    assert not await collector._queue_web_knowledge(dict(web_event, source="dds:/channel/request/test"), question)
    assert await collector._queue_web_knowledge(web_event, question)

    activity, published, calls = [], [], []

    async def push(event):
        activity.append(event)

    async def generate(**kwargs):
        calls.append(kwargs)
        if model_outcome == "failure":
            raise RuntimeError("endpoint unavailable")
        if model_outcome == "no_match":
            return {"role": "assistant", "content": "Hydraulic 的意思是液压的。"}
        return {
            "role": "assistant",
            "content": "请到一楼礼宾台办理行李寄存。失物保存 30 天。",
            "tool_calls": [{"function": {"name": "mcp__channel__channel_reply"}}],
        }

    monkeypatch.setattr(llm, "push_event", push)
    monkeypatch.setattr(llm.client, "call", generate)
    monkeypatch.setattr(ros2_bridge, "publish", lambda topic, data: published.append((topic, json.loads(data))))
    agent = llm.Event()
    agent._sys_tools = {"WebSearch": {"schema": {"name": "WebSearch"}}}
    await agent._one_turn(await collector.next_trigger())

    assert len(published) == 1
    topic, decision = published[0]
    assert topic == "/decision_core"
    assert decision["source"] == source and decision["decisions"] == []
    assert decision["text"] == {
        "answer": "请到一楼礼宾台办理行李寄存。失物保存 30 天。",
        "failure": excerpt,
        "no_match": "Hydraulic 的意思是液压的。",
    }[model_outcome]
    assert [event["payload"]["tool"] for event in activity if event["type"] == "mcp_call"] == [
        "search_knowledge"
    ]
    assert [event["type"] for event in activity].count("llm_request") == len(calls)
    assert len(calls) == 1
    call = calls[0]
    assert call["retry"] is False and call["tool_list"] == []
    expected = [] if model_outcome == "no_match" else [excerpt]
    assert json.loads(call["message_list"][-1]["content"]) == {"问题": question, "资料": expected}


@pytest.mark.parametrize("index_state", ["empty", "unavailable", "partial", "search_failure"])
async def test_web_agent_can_query_after_retrieval(decision_core, monkeypatch, tmp_path, index_state):
    monkeypatch.chdir(tmp_path)
    decision_core("hotel")
    store = KnowledgeStore("hotel")
    store.set_enabled(True)
    if index_state == "unavailable":
        def unavailable(*args):
            raise sqlite3.OperationalError("unavailable")
        monkeypatch.setattr(KnowledgeStore, "search", unavailable)
    elif index_state == "partial":
        store.ingest("手册.txt", "酒店今天供应早餐。".encode())
    config.main["desktop_tools"] = {"search": {"type": "baidu_search"}}
    question = "上海今天的天气怎么样？"
    web = {"_web_knowledge": {"scope": "hotel", "question": question}}
    activity, published, requests, queries = [], [], [], []

    async def push(event):
        activity.append(event)

    async def search(query):
        queries.append(query)
        if index_state == "search_failure":
            raise TimeoutError
        return "上海今天晴"

    async def generate(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            return {"role": "assistant", "content": "正在查询", "tool_calls": [
                {"id": name, "type": "function", "function": {
                    "name": name, "arguments": json.dumps({"query": "上海天气"})}}
                for name in ["task_create", "mcp__channel__channel_reply", "WebSearch"]
            ]}
        if index_state == "search_failure":
            return {"role": "assistant", "content": "暂时无法确认上海的天气。"}
        return {"role": "assistant", "content": "上海今天晴。"}

    monkeypatch.setattr(llm, "push_event", push)
    monkeypatch.setattr(llm.client, "call", generate)
    monkeypatch.setattr(ros2_bridge, "publish", lambda topic, data: published.append(json.loads(data)))
    agent = llm.Event()
    agent._sys_tools = {
        name: {"schema": {"name": name}, "object": search}
        for name in ["WebSearch", "task_create", "schedule_create", "finish"]
    }
    await agent._one_turn(web)
    assert [item["payload"]["tool"] for item in activity if item["type"] == "mcp_call"] == [
        "search_knowledge", "WebSearch"
    ]
    assert queries == ["上海天气"]
    assert len(requests) == 2 and all(request["retry"] is False for request in requests)
    assert requests[0]["tool_list"] == [{"type": "function", "function": {"name": "WebSearch"}}]
    assert requests[1]["tool_list"] == []
    query_result = requests[1]["message_list"][-1]["content"]
    if index_state == "search_failure":
        assert "查询暂不可用" in query_result
        expected = "暂时无法确认上海的天气。"
    else:
        assert query_result == "上海今天晴"
        expected = "上海今天晴。"
    assert [frame["text"] for frame in published] == [expected]
    assert published[0]["decisions"] == []
    assert [msg["content"] for msg in agent._current_turn] == [question, expected]
    assert not any(event["type"] in ("agent_thought", "llm_retry") for event in activity)
