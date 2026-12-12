import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.rag_knowledge import RagKnowledgePlugin


def test_retrieval_persistence_source_replacement_and_removal(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = uploads / "manual.md"
    source.write_text("# FAQ\n\n过热时请关闭电源并等待冷却。\n\nBattery: charge to 80%.", encoding="utf-8")
    cfg = {"data_dir": tmp_path / "db"}
    card = RagKnowledgePlugin(cfg, uploads)
    added = card.dispatch("import_document", {"file": str(source)})
    assert added["passages"] == 3

    source.unlink()
    card = RagKnowledgePlugin(cfg, uploads)
    result = card.dispatch("search", {"query": "过热怎么办", "top_k": 1})
    assert result == {"ok": True, "found": True, "results": [{
        "document_id": added["document_id"], "source": "manual.md",
        "start_line": 3, "end_line": 3, "excerpt": "过热时请关闭电源并等待冷却。",
    }]}
    assert card.dispatch("search", {"query": "battery"})["results"][0]["start_line"] == 5
    assert card.dispatch("search", {"query": "wheel"})["results"] == []

    source.write_text("Replacement procedure", encoding="utf-8")
    assert card.dispatch("import_document", {"file": str(source)})["replaced"]
    assert not card.dispatch("search", {"query": "battery"})["found"]
    assert len(card.dispatch("list_documents", {})["documents"]) == 1
    assert not card.dispatch("remove_document", {"document_id": added["document_id"]})["ok"]
    assert card.dispatch("remove_document", {"document_id": added["document_id"],
                                               "confirm": True})["removed"]
    assert not card.dispatch("search", {"query": "replacement"})["found"]


def test_invalid_import_preserves_old_index(tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = uploads / "manual.txt"
    source.write_text("charger", encoding="utf-8")
    card = RagKnowledgePlugin({"data_dir": tmp_path / "data"}, uploads)
    assert card.dispatch("import_document", {"file": str(source)})["ok"]
    source.write_bytes(b"\xff")
    assert not card.dispatch("import_document", {"file": str(source)})["ok"]
    outside = tmp_path / "other.txt"
    outside.write_text("outside")
    assert not card.dispatch("import_document", {"file": str(outside)})["ok"]
    assert card.dispatch("search", {"query": 'charger" ('})["found"]
    assert not card.dispatch("search", {"query": "-"})["ok"]
