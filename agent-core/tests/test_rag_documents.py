from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
import knowledge
from api.knowledge import router
from knowledge import KnowledgeStore


@pytest.fixture
def dashboard(monkeypatch, tmp_path):
    cards = [{'id': key, 'mcpId': 'agentcore', 'toolName': 'rag'} for key in ('hotel', 'other')]
    monkeypatch.setattr(config, 'main', {'canvas_layout': {'cards': cards}})
    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'test.db'))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client


def test_isolated_replace_preview_and_delete(dashboard):
    path = '/knowledge/hotel'
    data = '行李寄存' + '甲' * 720 + 'Lost luggage'
    response = dashboard.post(path, params={'name': '手册.md'}, content=data.encode())
    assert response.status_code == 201
    key = response.json()['id']
    assert dashboard.get(path).json() == [response.json()]
    assert dashboard.get(f'{path}/{key}').json()['text'] == data
    assert dashboard.get(f'{path}/{key}/original').content == data.encode()
    assert dashboard.get(f'/knowledge/other/{key}').status_code == 404
    assert dashboard.delete(f'/knowledge/other/{key}').status_code == 404
    store = KnowledgeStore('hotel')
    assert '寄存' in store.search('如何寄存行李')[0]
    assert 'luggage' in store.search('LUGGAGE')[0]
    new = dashboard.post(path, params={'name': '手册.md'}, content=b'checkin').json()['id']
    assert not store.search('行李')
    assert dashboard.delete(f'{path}/{key}').status_code == 404
    assert dashboard.delete(f'{path}/{new}').is_success
    assert not store.search('checkin')
    assert dashboard.get(f'{path}/{new}/original').status_code == 404


def test_failed_write_keeps_document(dashboard, monkeypatch):
    path = '/knowledge/hotel'
    assert dashboard.post(path, params={'name': 'a.txt'}, content=b'room').is_success
    monkeypatch.setattr(knowledge, 'MAX_BYTES', 4)
    for name, data, status in [('a.txt', b'longer', 400), ('a.txt', b'\xff', 400),
                               ('a.pdf', b'invalid', 400), ('a.docx', b'invalid', 400),
                               ('../a.txt', b'bad', 400), ('a.txt', b'x' * 262145, 413)]:
        assert dashboard.post(path, params={'name': name}, content=data).status_code == status
    assert KnowledgeStore('hotel').search('room') == ['room']
    config.main['canvas_layout']['cards'].clear()
    assert dashboard.get(path).status_code == 409


def test_word_and_pdf(dashboard):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    word = BytesIO()
    with ZipFile(word, 'w') as archive:
        archive.writestr('word/document.xml', '''
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body><w:p><w:r><w:t>早餐供应时间</w:t></w:r></w:p></w:body>
            </w:document>''')
    pdf = BytesIO()
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    page[NameObject('/Resources')] = DictionaryObject({
        NameObject('/Font'): DictionaryObject({NameObject('/F1'): DictionaryObject({
            NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
            NameObject('/BaseFont'): NameObject('/Helvetica'),
        })}),
    })
    content = DecodedStreamObject()
    content.set_data(b'BT /F1 12 Tf 24 700 Td (Reception) Tj ET')
    page.replace_contents(content)
    writer.write(pdf)
    for name, file in [('manual.docx', word), ('hotel.pdf', pdf)]:
        result = dashboard.post('/knowledge/hotel', params={'name': name}, content=file.getvalue())
        assert result.status_code == 201, result.text
    store = KnowledgeStore('hotel')
    assert store.search('早餐') == ['早餐供应时间']
    assert store.search('reception') == ['Reception']
