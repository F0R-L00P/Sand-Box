import torch
from pathlib import Path
from docling.document_converter import DocumentConverter

## Checking for GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(
    f"GPU device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}"
)


# Docling automatically uses GPU when available


# Granite Docling V2 2B: page images -> DocLang -> DoclingDocument
# Method from the model card: https://huggingface.co/ibm-granite/granite-docling-v2-2b
import time

import pypdfium2 as pdfium
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import DoclingDocument
from transformers import AutoModelForImageTextToText, AutoProcessor

PDF_PATH = Path(
    r"C:\Users\behna\OneDrive\Documents\GitHub\Sand-Box\RelayComponents\RelayComponents.pdf"
)
OUTPUT_DIR = PDF_PATH.parent / "output_granite_v2"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_ID = "ibm-granite/granite-docling-v2-2b"
PROMPT = "<doclang>"  # whole page; e.g. "<doclang> [<table>]" for tables only
RENDER_DPI = 144  # resolution recommended by the model card


# 1. Render each PDF page to an image (the model reads images, not PDFs)
pdf = pdfium.PdfDocument(PDF_PATH)
page_images = [
    pdf[i].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")
    for i in range(len(pdf))
]
pdf.close()
print(f"Rendered {len(page_images)} pages at {RENDER_DPI} DPI")


# 2. Load the model onto the GPU (first run downloads ~5.4 GB from Hugging Face)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cuda",
    # Hub kernels (liger) need triton, which isn't available on Windows.
    # They only speed things up; output is the same without them.
    use_kernels=False,
)
model.eval()


# 3. Convert each page to DocLang
def page_to_doclang(image):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=16384, do_sample=False)

    # skip_special_tokens=False is required: the DocLang tags are special tokens
    doclang = processor.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False
    )
    return doclang.removesuffix(processor.tokenizer.eos_token)


page_doclang = []
for page_no, image in enumerate(page_images, start=1):
    start = time.perf_counter()
    doclang = page_to_doclang(image)
    page_doclang.append(doclang)
    # Keep the raw model output per page, useful when a page looks wrong
    (OUTPUT_DIR / f"page_{page_no:03d}.doclang.xml").write_text(
        doclang, encoding="utf-8"
    )
    print(f"Page {page_no}/{len(page_images)}: {time.perf_counter() - start:.1f}s")


# 4. Build one DoclingDocument from all pages and save it
deserializer = DocLangDocDeserializer()
page_docs = [
    deserializer.deserialize_str(text, page_no=page_no)
    for page_no, text in enumerate(page_doclang, start=1)
]
v2_doc = DoclingDocument.concatenate(page_docs)
v2_doc.name = PDF_PATH.stem

v2_doc.save_as_markdown(OUTPUT_DIR / f"{PDF_PATH.stem}.md")
v2_doc.save_as_html(OUTPUT_DIR / f"{PDF_PATH.stem}.html")
v2_doc.save_as_json(OUTPUT_DIR / f"{PDF_PATH.stem}.json")
print(f"Saved Markdown, HTML and JSON to {OUTPUT_DIR}")


# 5. Review: same checks as for the standard docling output
print(
    f"pages={v2_doc.num_pages()} texts={len(v2_doc.texts)} "
    f"tables={len(v2_doc.tables)} pictures={len(v2_doc.pictures)}"
)
for i, table in enumerate(v2_doc.tables):
    page = table.prov[0].page_no if table.prov else "?"
    print(f"\n--- Table {i} (page {page}) ---")
    print(table.export_to_dataframe(doc=v2_doc))
