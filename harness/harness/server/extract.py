"""Извлечение содержимого вложений: текстовые форматы, xlsx/docx/pptx/pdf.

Каждый формат → текст (для промпта) или картинки страниц (для VLM).
Зависимости импортируются лениво — модуль работает даже без них (только text).
"""
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".log",
             ".py", ".js", ".ts", ".rb", ".go", ".rs", ".java", ".c", ".cpp",
             ".h", ".xml", ".yaml", ".yml", ".sh", ".sql", ".ini", ".cfg",
             ".toml", ".html", ".css"}

MAX_TEXT_CHARS = 60_000    # потолок извлечённого текста (~15k токенов)
MAX_SHEET_ROWS = 120       # строк на лист xlsx
MAX_PDF_IMAGE_PAGES = 10   # страниц при рендере скана PDF


def kind_for(name: str) -> str:
    """Классификатор вложения по расширению; '' — не поддерживается."""
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in TEXT_EXTS:
        return "text"
    if ext in (".xlsx", ".xlsm"):
        return "xlsx"
    if ext == ".pdf":
        return "pdf"
    if ext == ".pptx":
        return "pptx"
    if ext == ".docx":
        return "docx"
    return ""


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1251", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _truncate(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[... обрезано: {len(text) - limit} из {len(text)} символов]"


def extract_text(path: Path) -> str:
    return _truncate(_read_text_file(path))


def extract_xlsx(path: Path) -> str:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= MAX_SHEET_ROWS:
                rows.append("...")
                break
            cells = ["" if c is None else str(c) for c in row]
            if any(cells):
                rows.append(" | ".join(cells))
        out.append(f"Лист «{ws.title}» (всего строк: {ws.max_row}):\n" + "\n".join(rows))
    wb.close()
    return _truncate("\n\n".join(out))


def extract_docx(path: Path) -> str:
    import docx
    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text for c in row.cells))
    return _truncate("\n".join(parts))


def extract_pptx(path: Path) -> str:
    from pptx import Presentation
    prs = Presentation(str(path))
    out = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = "".join(run.text for run in para.runs)
                    if t.strip():
                        texts.append(t)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    texts.append(" | ".join(c.text for c in row.cells))
        block = f"Слайд {i}:\n" + "\n".join(texts)
        try:
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    block += f"\n[Заметки: {notes}]"
        except Exception:  # noqa: BLE001 — заметки необязательны
            pass
        out.append(block)
    return _truncate("\n\n".join(out))


def extract_pdf(path: Path, shots_dir: Path, prefix: str = ""):
    """Возвращает (text, [image_paths]).

    Текстовый PDF → текст; скан (мало текста на страницу) → рендер страниц
    в PNG (VLM sees layout/graphics). Путь (б) важнее для сканов и графиков."""
    import fitz
    doc = fitz.open(str(path))
    pages_text = [page.get_text("text") for page in doc]
    total = sum(len(t.strip()) for t in pages_text)
    avg = total / max(1, len(pages_text))
    if avg >= 50:  # текстовый — извлекаем текст
        full = "\n\n".join(f"[стр. {i + 1}]\n{t}" for i, t in enumerate(pages_text)
                           if t.strip())
        doc.close()
        return _truncate(full), []
    # скан — рендерим страницы в картинки
    imgs = []
    n = min(len(pages_text), MAX_PDF_IMAGE_PAGES)
    for i in range(n):
        pix = doc[i].get_pixmap(dpi=150)
        out = Path(shots_dir) / f"{prefix}page_{i + 1}.png"
        pix.save(str(out))
        imgs.append(str(out))
    npages = len(pages_text)
    doc.close()
    note = f"[Скан: {npages} стр.; показаны первые {n} картинками для анализа]"
    return note, imgs
