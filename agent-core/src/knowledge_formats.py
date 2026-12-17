"""Extract searchable content from PDF pages and Word body paragraphs."""

from io import BytesIO
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDecodeError

MAX_PDF_PAGES = 200
MAX_PDF_STREAM_BYTES = 12 * 1024 * 1024
MAX_WORD_XML_BYTES = 6 * 1024 * 1024
_WORD_NAMESPACES = (
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "http://purl.oclc.org/ooxml/wordprocessingml/main",
)


def pdf_pages(data: bytes):
    from pypdf import PdfReader, apply_configuration
    from pypdf.errors import PyPdfError

    if not data.startswith(b"%PDF-"):
        raise ValueError("文件不是有效的 PDF")
    try:
        with apply_configuration(
            page_tree_maximum_entries=4 * MAX_PDF_PAGES,
            array_based_stream_maximum_output_length=MAX_PDF_STREAM_BYTES,
            zlib_maximum_output_length=MAX_PDF_STREAM_BYTES,
            lzw_maximum_output_length=MAX_PDF_STREAM_BYTES,
            run_length_maximum_output_length=MAX_PDF_STREAM_BYTES,
            brotli_maximum_output_length=MAX_PDF_STREAM_BYTES,
            jbig2_maximum_output_length=MAX_PDF_STREAM_BYTES,
            stream_decoding_work_maximum_length=3 * MAX_PDF_STREAM_BYTES,
            stream_parsing_work_maximum_count=500_000,
        ):
            document = PdfReader(BytesIO(data))
            if document.is_encrypted:
                raise ValueError("请先解除 PDF 的密码保护，再上传")
            if len(document.pages) > MAX_PDF_PAGES:
                raise ValueError(f"PDF 超过 {MAX_PDF_PAGES} 页，请拆分后上传")
            for page in document.pages:
                yield page.extract_text()
    except (PyPdfError, KeyError, IndexError, TypeError, RecursionError, ZipDecodeError) as error:
        raise ValueError("无法读取 PDF，请检查文件或重新导出") from error


def word_paragraphs(data: bytes):
    from defusedxml.common import DefusedXmlException
    from defusedxml.ElementTree import fromstring

    try:
        with ZipFile(BytesIO(data)) as archive:
            entry = archive.getinfo("word/document.xml")
            if entry.file_size > MAX_WORD_XML_BYTES:
                raise ValueError("Word 正文过大，请拆分后上传")
            with archive.open(entry) as stream:
                xml = stream.read(MAX_WORD_XML_BYTES + 1)
            if len(xml) > MAX_WORD_XML_BYTES:
                raise ValueError("Word 正文过大，请拆分后上传")
        root = fromstring(xml, forbid_dtd=True)
    except (BadZipFile, KeyError, ParseError, DefusedXmlException, NotImplementedError,
            RuntimeError, EOFError, ZipDecodeError) as error:
        raise ValueError("无法读取 Word 文件，请保存为有效的 .docx 后上传") from error

    namespace = next((f"{{{uri}}}" for uri in _WORD_NAMESPACES
                      if root.tag == f"{{{uri}}}document"), None)
    body = root.find(f"{namespace}body") if namespace else None
    if body is None:
        raise ValueError("Word 文件缺少正文")

    paragraph_tag = f"{namespace}p"
    text_tag = f"{namespace}t"
    whitespace = {f"{namespace}{tag}" for tag in ("tab", "br", "cr")}
    for paragraph in body.iter(paragraph_tag):
        parts = []
        pending = list(reversed(paragraph))
        while pending:
            element = pending.pop()
            if element.tag == paragraph_tag:
                continue
            pending.extend(reversed(element))
            if element.tag == text_tag:
                parts.append(element.text or "")
            elif element.tag in whitespace:
                parts.append(" ")
        yield "".join(parts)
