from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption

opts = PdfPipelineOptions()
opts.do_ocr = False                      # digital PDF: use the text layer
opts.do_table_structure = True
opts.table_structure_options.mode = TableFormerMode.ACCURATE
opts.table_structure_options.do_cell_matching = True   # map cells back to PDF text
opts.generate_picture_images = True
opts.images_scale = 2.0

conv = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)

def convert_pdf(pdf_path):
    result = conv.convert(pdf_path)
    doc = result.document
    return doc
