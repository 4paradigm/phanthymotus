from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import auth
import config
from api.knowledge import router
from event.llm import _knowledge_tools
from knowledge import KnowledgeStore, MAX_BYTES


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

        decision_core("repair")
        replaced = client.post(path + "/documents", params={"scope": "repair", "name": "手册.md"},
                               content=b"Replacement procedure")
        assert replaced.status_code == 201 and replaced.json()["replaced"]
        assert not KnowledgeStore("repair").search("battery")["found"]
        assert client.delete(delete, params={"scope": "repair"}).status_code == 404
        new_id = replaced.json()["document_id"]
        assert client.delete(path + "/documents/" + new_id, params={"scope": "repair"}).status_code == 200
        assert client.get(path).json()["documents"] == []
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
