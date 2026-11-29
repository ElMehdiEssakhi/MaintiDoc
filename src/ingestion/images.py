from docling_core.types.doc import PictureItem, SectionHeaderItem, TitleItem
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from config import MIN_IMG_PX, IMAGES_ROOT
from llama_index.core import Settings
from pathlib import Path


import time

class ImageDescriptionError(RuntimeError):
    pass

def extract_images(doc, doc_id):
    out_dir = IMAGES_ROOT / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    heading, records, n = None, [], 0
    for item, _ in doc.iterate_items():
        if isinstance(item, (SectionHeaderItem, TitleItem)):
            heading = item.text
        elif isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img is None or img.width < MIN_IMG_PX or img.height < MIN_IMG_PX:
                continue
            n += 1
            page = item.prov[0].page_no if item.prov else None
            path = out_dir / f"p{page}_img{n}.png"
            img.save(path)
            records.append({
                "path": str(path),
                "page": page,
                "caption": item.caption_text(doc) or "",
                "heading": heading or "",
            })
    return records



"""def describe_image(rec):
    prompt = (
        "Describe this image from a document for search purposes. "
        "State what it shows, any visible text, numbers, axes, labels and the key takeaway. "
        f"Section: {rec['heading'] or 'unknown'}. Caption: {rec['caption'] or 'none'}."
    )
    msg = ChatMessage(role="user", blocks=[TextBlock(text=prompt), ImageBlock(path=Path(rec["path"]))])
    return Settings.llm.chat([msg]).message.content.strip()"""



def describe_image(rec, retries=3, wait=3.0):
    prompt = (
        "Describe this image from a document for search purposes. "
        "State what it shows, any visible text, numbers, axes, labels and the key takeaway. "
        f"Section: {rec['heading'] or 'unknown'}. Caption: {rec['caption'] or 'none'}."
    )
    msg = ChatMessage(role="user", blocks=[TextBlock(text=prompt), ImageBlock(path=Path(rec["path"]))])

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            resp = Settings.llm.chat([msg])
            text = resp.message.content
            if text and text.strip():
                return text.strip()
            last_error = f"empty response (finish_reason={getattr(resp.raw, 'choices', [None])[0] and resp.raw.choices[0].finish_reason})"
        except Exception as e:           # network errors, rate limits, API errors
            last_error = repr(e)
        time.sleep(wait * attempt)       # back off a bit more each time

    raise ImageDescriptionError(
        f"No description for {rec['path']} (page {rec['page']}) after {retries} attempts: {last_error}"
    )