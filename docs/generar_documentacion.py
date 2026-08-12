"""
generar_documentacion.py
========================

Genera la documentación COMPLETA de GIANA en formato PDF.

GIANA es la asistente de viajes del Geoparque Manantiales Serranos (Lavalleja,
Uruguay). Este script crea un PDF que explica, "para que lo entienda un niño",
cada componente, funcionalidad y uso del proyecto.

Cómo ejecutarlo (desde la raíz del proyecto, con el venv activo):

    venv\\Scripts\\python.exe docs\\generar_documentacion.py

El PDF se guarda en: docs/GIANA_Documentacion.pdf

Solo depende de `reportlab` (pip install reportlab).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

# -------------------------------------------------------------------------
# Paleta de colores (inspirada en las sierras y manantiales del geoparque)
# -------------------------------------------------------------------------
VERDE = colors.HexColor("#2f6b4f")
VERDE_CLARO = colors.HexColor("#5a9c7d")
AGUA = colors.HexColor("#3a8fa6")
TIERRA = colors.HexColor("#b9742f")
CREMA = colors.HexColor("#f4f1ea")
GRIS = colors.HexColor("#5b6670")
CASI_NEGRO = colors.HexColor("#1f2a30")
CODIGO_BG = colors.HexColor("#f0f3f1")
CAJA_BG = colors.HexColor("#eaf4ef")
CAJA_BORDE = colors.HexColor("#bfe0cf")

OUTPUT_PATH = Path(__file__).resolve().parent / "GIANA_Documentacion.pdf"


# -------------------------------------------------------------------------
# Estilos de texto
# -------------------------------------------------------------------------
def build_styles() -> dict:
    base = getSampleStyleSheet()
    styles: dict = {}

    styles["title"] = ParagraphStyle(
        "GianaTitle", parent=base["Title"], fontName="Helvetica-Bold",
        fontSize=30, leading=36, textColor=VERDE, alignment=TA_CENTER, spaceAfter=6,
    )
    styles["subtitle"] = ParagraphStyle(
        "GianaSubtitle", parent=base["Normal"], fontName="Helvetica",
        fontSize=14, leading=20, textColor=AGUA, alignment=TA_CENTER, spaceAfter=4,
    )
    styles["cover_small"] = ParagraphStyle(
        "GianaCoverSmall", parent=base["Normal"], fontName="Helvetica",
        fontSize=10.5, leading=16, textColor=GRIS, alignment=TA_CENTER,
    )
    styles["h1"] = ParagraphStyle(
        "GianaH1", parent=base["Heading1"], fontName="Helvetica-Bold",
        fontSize=19, leading=24, textColor=colors.white, spaceBefore=6, spaceAfter=10,
        backColor=VERDE, borderPadding=(8, 8, 8, 8), leftIndent=0,
    )
    styles["h2"] = ParagraphStyle(
        "GianaH2", parent=base["Heading2"], fontName="Helvetica-Bold",
        fontSize=14.5, leading=19, textColor=VERDE, spaceBefore=14, spaceAfter=6,
    )
    styles["h3"] = ParagraphStyle(
        "GianaH3", parent=base["Heading3"], fontName="Helvetica-Bold",
        fontSize=12, leading=16, textColor=AGUA, spaceBefore=10, spaceAfter=4,
    )
    styles["body"] = ParagraphStyle(
        "GianaBody", parent=base["Normal"], fontName="Helvetica",
        fontSize=10.5, leading=16, textColor=CASI_NEGRO, alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    styles["bullet"] = ParagraphStyle(
        "GianaBullet", parent=styles["body"], alignment=TA_LEFT, spaceAfter=3,
    )
    styles["code"] = ParagraphStyle(
        "GianaCode", parent=base["Code"], fontName="Courier", fontSize=8.6,
        leading=12, textColor=CASI_NEGRO, backColor=CODIGO_BG,
        borderColor=colors.HexColor("#d4ded7"), borderWidth=0.6,
        borderPadding=(7, 7, 7, 7), spaceBefore=4, spaceAfter=8,
    )
    styles["box_title"] = ParagraphStyle(
        "GianaBoxTitle", parent=base["Normal"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=15, textColor=VERDE, spaceAfter=3,
    )
    styles["box_body"] = ParagraphStyle(
        "GianaBoxBody", parent=base["Normal"], fontName="Helvetica",
        fontSize=10, leading=15, textColor=CASI_NEGRO, alignment=TA_JUSTIFY,
    )
    styles["toc"] = ParagraphStyle(
        "GianaToc", parent=base["Normal"], fontName="Helvetica",
        fontSize=11, leading=20, textColor=CASI_NEGRO,
    )
    styles["caption"] = ParagraphStyle(
        "GianaCaption", parent=base["Normal"], fontName="Helvetica-Oblique",
        fontSize=9, leading=13, textColor=GRIS, alignment=TA_CENTER, spaceAfter=10,
    )
    return styles


# -------------------------------------------------------------------------
# Helpers para construir contenido
# -------------------------------------------------------------------------
class Doc:
    """Pequeño ayudante para ir agregando elementos al PDF."""

    def __init__(self, styles: dict):
        self.s = styles
        self.flow: list = []

    def h1(self, text: str):
        self.flow.append(Paragraph(text, self.s["h1"]))

    def h2(self, text: str):
        self.flow.append(Paragraph(text, self.s["h2"]))

    def h3(self, text: str):
        self.flow.append(Paragraph(text, self.s["h3"]))

    def p(self, text: str):
        self.flow.append(Paragraph(text, self.s["body"]))

    def bullets(self, items: list[str]):
        lista = ListFlowable(
            [ListItem(Paragraph(t, self.s["bullet"]), leftIndent=10) for t in items],
            bulletType="bullet", bulletColor=VERDE_CLARO, bulletFontSize=8,
            leftIndent=14, spaceBefore=2, spaceAfter=6,
        )
        self.flow.append(lista)

    def steps(self, items: list[str]):
        lista = ListFlowable(
            [ListItem(Paragraph(t, self.s["bullet"]), leftIndent=10) for t in items],
            bulletType="1", bulletColor=AGUA, bulletFontName="Helvetica-Bold",
            leftIndent=16, spaceBefore=2, spaceAfter=6,
        )
        self.flow.append(lista)

    def code(self, text: str):
        self.flow.append(Preformatted(text, self.s["code"]))

    def caption(self, text: str):
        self.flow.append(Paragraph(text, self.s["caption"]))

    def box(self, title: str, text: str):
        """Caja resaltada para analogías 'para niños'."""
        inner = [
            Paragraph(title, self.s["box_title"]),
            Paragraph(text, self.s["box_body"]),
        ]
        tabla = Table([[inner]], colWidths=[16.0 * cm])
        tabla.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), CAJA_BG),
                    ("BOX", (0, 0), (-1, -1), 0.8, CAJA_BORDE),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, VERDE),
                ]
            )
        )
        self.flow.append(Spacer(1, 2))
        self.flow.append(tabla)
        self.flow.append(Spacer(1, 8))

    def kv_table(self, header: list[str], rows: list[list[str]]):
        data = [header] + rows
        # Convertimos cada celda en Paragraph para permitir ajuste de línea.
        cell_style = ParagraphStyle(
            "Cell", parent=self.s["body"], fontSize=9, leading=12,
            alignment=TA_LEFT, spaceAfter=0,
        )
        head_style = ParagraphStyle(
            "Head", parent=cell_style, textColor=colors.white,
            fontName="Helvetica-Bold",
        )
        data_p = [[Paragraph(c, head_style) for c in header]]
        for row in rows:
            data_p.append([Paragraph(c, cell_style) for c in row])

        col0 = 4.7 * cm
        col1 = 11.3 * cm
        tabla = Table(data_p, colWidths=[col0, col1], repeatRows=1)
        tabla.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), VERDE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CREMA]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4ded7")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        self.flow.append(tabla)
        self.flow.append(Spacer(1, 10))

    def spacer(self, h: float = 8):
        self.flow.append(Spacer(1, h))

    def page_break(self):
        self.flow.append(PageBreak())


# -------------------------------------------------------------------------
# Encabezado y pie de página (con número de página)
# -------------------------------------------------------------------------
def _header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4

    # Línea y título superior (excepto en portada, page 1).
    if doc.page > 1:
        canvas.setStrokeColor(VERDE_CLARO)
        canvas.setLineWidth(0.8)
        canvas.line(2 * cm, height - 1.5 * cm, width - 2 * cm, height - 1.5 * cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRIS)
        canvas.drawString(
            2 * cm, height - 1.3 * cm,
            "GIANA - Asistente de Viajes | Geoparque Manantiales Serranos",
        )

    # Pie: línea + numero de pagina.
    canvas.setStrokeColor(colors.HexColor("#d4ded7"))
    canvas.setLineWidth(0.6)
    canvas.line(2 * cm, 1.5 * cm, width - 2 * cm, 1.5 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRIS)
    canvas.drawCentredString(width / 2, 1.0 * cm, f"Pagina {doc.page}")
    canvas.drawRightString(width - 2 * cm, 1.0 * cm, "Documentacion tecnica")
    canvas.restoreState()


def build_document() -> BaseDocTemplate:
    doc = BaseDocTemplate(
        str(OUTPUT_PATH), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="Documentacion de GIANA",
        author="Equipo GIANA",
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin,
        doc.width, doc.height, id="main",
    )
    doc.addPageTemplates(
        [PageTemplate(id="conHeader", frames=[frame], onPage=_header_footer)]
    )
    return doc


# -------------------------------------------------------------------------
# Contenido: portada
# -------------------------------------------------------------------------
def add_cover(d: Doc):
    d.spacer(70)
    d.flow.append(Paragraph("GIANA", d.s["title"]))
    d.flow.append(Paragraph("Asistente de Viajes del Geoparque Manantiales Serranos", d.s["subtitle"]))
    d.flow.append(Paragraph("Lavalleja, Uruguay", d.s["subtitle"]))
    d.spacer(30)
    d.flow.append(
        Paragraph(
            "Documentacion completa del proyecto<br/>"
            "Explicada paso a paso, de forma simple, para que la entienda cualquiera.",
            d.s["cover_small"],
        )
    )
    d.spacer(60)
    d.flow.append(
        Paragraph(
            f"Version del documento: {date.today().strftime('%d/%m/%Y')}<br/>"
            "Tecnologias: Python - Streamlit - Qdrant - LangGraph - FastEmbed - Featherless AI",
            d.s["cover_small"],
        )
    )
    d.page_break()


# -------------------------------------------------------------------------
# Contenido: indice
# -------------------------------------------------------------------------
def add_toc(d: Doc):
    d.h1("Indice")
    secciones = [
        "1. Que es GIANA (explicado facil)",
        "2. La idea grande: que es un RAG",
        "3. Mapa del proyecto (todas las carpetas y archivos)",
        "4. El viaje de una pregunta (paso a paso)",
        "5. Componentes del cerebro (carpeta giana/)",
        "     5.1 config.py - la libreta de ajustes",
        "     5.2 El archivo .env - los secretos",
        "     5.3 embeddings.py - traductor a numeros",
        "     5.4 qdrant_store.py - la biblioteca con superpoderes",
        "     5.5 prompts.py - la personalidad de GIANA",
        "     5.6 guardrails.py - respuestas rapidas",
        "     5.7 formatting.py - ordenar la informacion",
        "     5.8 retriever.py - el buscador",
        "     5.9 ai_client_config.py - el telefono al proveedor de IA",
        "     5.10 state.py - la mochila de datos",
        "     5.11 graph.py - el director de orquesta",
        "     5.12 __init__.py - la puerta de entrada",
        "6. Componentes de ingesta (carpeta ingestion/)",
        "     6.1 extract.py - sacar el texto",
        "     6.2 load_documents.py - leer la carpeta",
        "     6.3 chunk_text.py - cortar en pedacitos",
        "     6.4 ingest_to_qdrant.py - guardar todo",
        "7. Las pantallas (app.py y start_ingest.py)",
        "8. Como usar GIANA (guia practica)",
        "9. Tabla de configuracion (.env)",
        "10. Glosario para curiosos",
        "11. Problemas comunes y soluciones",
    ]
    for s in secciones:
        d.flow.append(Paragraph(s, d.s["toc"]))
    d.page_break()


# -------------------------------------------------------------------------
# 1. Que es GIANA
# -------------------------------------------------------------------------
def add_intro(d: Doc):
    d.h1("1. Que es GIANA (explicado facil)")
    d.p(
        "GIANA es una asistente de viajes que vive en una pagina web. Su trabajo "
        "es ayudarte a planear un paseo por el <b>Geoparque Manantiales Serranos</b>, "
        "una region preciosa del departamento de Lavalleja, en Uruguay, con sierras, "
        "manantiales, senderos y pueblos como Minas y Villa Serrana."
    )
    d.p(
        "Vos le escribis una pregunta (por ejemplo: \"que puedo visitar en un fin de "
        "semana?\") y GIANA te responde con recomendaciones, como lo haria una guia "
        "local que conoce muy bien la zona."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "GIANA es como una amiga muy viajera que leyo un monton de folletos sobre el "
        "geoparque. Cuando le preguntas algo, primero busca en sus folletos la "
        "informacion correcta y despues te la cuenta con sus propias palabras, de "
        "forma simpatica y facil de entender.",
    )
    d.h2("Que la hace especial")
    d.bullets(
        [
            "<b>No inventa:</b> usa informacion real guardada en una base de datos.",
            "<b>Conversa natural:</b> habla en espanol rioplatense, calida y cercana.",
            "<b>Es rapida:</b> la respuesta aparece escribiendose, palabra por palabra.",
            "<b>Es honesta:</b> si no sabe un dato, lo dice en vez de inventarlo.",
        ]
    )
    d.page_break()


# -------------------------------------------------------------------------
# 2. Que es un RAG
# -------------------------------------------------------------------------
def add_rag(d: Doc):
    d.h1("2. La idea grande: que es un RAG")
    d.p(
        "GIANA usa una tecnica que se llama <b>RAG</b>. Son las iniciales en ingles de "
        "<i>Retrieval Augmented Generation</i>, que en espanol seria algo como "
        "\"generacion de respuestas con ayuda de una busqueda\"."
    )
    d.p("Suena complicado, pero la idea es muy simple y tiene dos pasos:")
    d.steps(
        [
            "<b>Buscar (Retrieval):</b> primero busca en una biblioteca los textos que "
            "tienen que ver con tu pregunta.",
            "<b>Responder (Generation):</b> despues le pasa esos textos a un modelo de "
            "inteligencia artificial para que escriba una respuesta usando esa informacion.",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como hacer la tarea: primero buscas en los libros la pagina que habla del "
        "tema (eso es 'buscar'), y despues escribis la respuesta con tus palabras pero "
        "mirando lo que dice el libro (eso es 'responder'). Asi no te equivocas ni "
        "inventas cosas.",
    )
    d.p(
        "Gracias al RAG, GIANA combina lo mejor de dos mundos: la <b>precision</b> de "
        "tener informacion verificada y la <b>naturalidad</b> de un asistente que sabe "
        "conversar."
    )
    d.page_break()


# -------------------------------------------------------------------------
# 3. Mapa del proyecto
# -------------------------------------------------------------------------
def add_map(d: Doc):
    d.h1("3. Mapa del proyecto")
    d.p("El proyecto esta organizado en carpetas. Aca tenes el mapa completo:")
    d.code(
        "RAG-doll/\n"
        "|-- app.py                 -> La pantalla del chat (lo que usa el visitante)\n"
        "|-- start_ingest.py        -> La pantalla para cargar documentos (admin)\n"
        "|-- requirements.txt       -> Lista de librerias que necesita el proyecto\n"
        "|-- .env                   -> Los secretos y ajustes (claves, direcciones)\n"
        "|-- README.md              -> Explicacion corta del proyecto\n"
        "|\n"
        "|-- giana/                 -> EL CEREBRO de GIANA\n"
        "|   |-- config.py          -> Lee los ajustes\n"
        "|   |-- embeddings.py      -> Convierte texto en numeros\n"
        "|   |-- qdrant_store.py    -> Habla con la base de datos vectorial\n"
        "|   |-- prompts.py         -> La personalidad y las instrucciones\n"
        "|   |-- guardrails.py      -> Respuestas fijas rapidas\n"
        "|   |-- formatting.py      -> Ordena la informacion para el modelo\n"
        "|   |-- retriever.py       -> Busca los textos relevantes\n"
        "|   |-- ai_client_config.py-> Llama al proveedor de IA en la nube\n"
        "|   |-- state.py           -> La 'mochila' de datos del flujo\n"
        "|   |-- graph.py           -> Coordina todos los pasos (LangGraph)\n"
        "|   '-- __init__.py        -> La puerta de entrada del paquete\n"
        "|\n"
        "|-- ingestion/             -> LA COCINA (preparar documentos)\n"
        "|   |-- extract.py         -> Saca el texto de .txt, .md y .pdf\n"
        "|   |-- load_documents.py  -> Lee la carpeta de documentos\n"
        "|   |-- chunk_text.py      -> Corta los textos en pedacitos\n"
        "|   '-- ingest_to_qdrant.py-> Guarda todo en la base de datos\n"
        "|\n"
        "|-- data/documents/        -> Aca pones tus archivos (textos del geoparque)\n"
        "'-- docs/                  -> Documentacion (este PDF vive aca)\n"
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Pensalo como una casa: 'giana/' es el cerebro que piensa, 'ingestion/' es la "
        "cocina donde se preparan los ingredientes (los documentos), 'data/' es la "
        "alacena donde guardas la comida, y 'app.py' es la puerta por donde entran "
        "los visitantes a hacer preguntas.",
    )
    d.page_break()


# -------------------------------------------------------------------------
# 4. El viaje de una pregunta
# -------------------------------------------------------------------------
def add_journey(d: Doc):
    d.h1("4. El viaje de una pregunta")
    d.p(
        "Cuando escribis una pregunta, esta hace un pequeno viaje por dentro de GIANA "
        "antes de volver convertida en respuesta. Estos son los pasos:"
    )
    d.steps(
        [
            "<b>Normalizar:</b> se limpia la pregunta (se pasa a minusculas, se quitan "
            "tildes y signos) para poder compararla facil.",
            "<b>Respuesta fija:</b> se revisa si es una pregunta tipica con respuesta "
            "lista (por ejemplo \"quien sos?\"). Si lo es, responde al instante.",
            "<b>Buscar contexto:</b> si no era fija, convierte la pregunta en numeros y "
            "busca en Qdrant los fragmentos mas parecidos.",
            "<b>Generar:</b> arma un mensaje con esos fragmentos y se lo manda al modelo "
            "de IA (Featherless), que escribe la respuesta final.",
            "<b>Mostrar:</b> la respuesta aparece en la pantalla escribiendose de a poco "
            "(streaming), y debajo se ven las fuentes usadas.",
        ]
    )
    d.h2("El mismo viaje, dibujado")
    d.code(
        "  Tu pregunta\n"
        "      |\n"
        "      v\n"
        "  [normalize] --> limpia el texto\n"
        "      |\n"
        "      v\n"
        "  [fixed_answer] --> es una pregunta tipica?  --SI--> Respuesta lista --> FIN\n"
        "      |\n"
        "      | NO\n"
        "      v\n"
        "  [retrieve] --> busca textos en Qdrant\n"
        "      |\n"
        "      v\n"
        "  [generate] --> Featherless escribe la respuesta\n"
        "      |\n"
        "      v\n"
        "   Respuesta en pantalla (palabra por palabra)\n"
    )
    d.caption("Figura: el recorrido de una pregunta dentro de GIANA.")
    d.page_break()


# -------------------------------------------------------------------------
# 5. Componentes del cerebro (giana/)
# -------------------------------------------------------------------------
def add_brain(d: Doc):
    d.h1("5. Componentes del cerebro (carpeta giana/)")
    d.p(
        "Aca vive toda la inteligencia de GIANA. Cada archivo tiene UNA tarea clara. "
        "Vamos a verlos uno por uno."
    )

    # 5.1 config.py
    d.h2("5.1 config.py - la libreta de ajustes")
    d.p(
        "Este archivo junta TODOS los ajustes del proyecto en un solo lugar: la clave "
        "de Featherless, la direccion de Qdrant, que modelo usar, cuantos textos buscar, "
        "el tamano del contexto, etc. Los lee desde el archivo .env."
    )
    d.h3("Por que existe")
    d.bullets(
        [
            "Para no repetir la lectura de variables en todos lados.",
            "Para tener valores por defecto claros si falta algun ajuste.",
            "Para avisar de forma amable si falta algo importante (funcion validate).",
        ]
    )
    d.h3("Ajustes mas importantes que define")
    d.bullets(
        [
            "<b>FEATHERLESS_MODEL_BASE:</b> el modelo que responde a las personas.",
            "<b>AI_MAX_TOKENS (2048):</b> el maximo de tokens que puede generar una respuesta.",
            "<b>TOP_K (8):</b> cuantos fragmentos de texto recuperar por pregunta.",
            "<b>SCORE_THRESHOLD (0.30):</b> que tan parecido tiene que ser un texto para usarlo.",
            "<b>MAX_CONTEXT_CHARS (24000):</b> tope de texto que se le manda al modelo.",
            "<b>AI_TEMPERATURE (0.2):</b> que tan 'creativo' es el modelo (bajo = mas seguro y estable).",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "config.py es como el tablero de control de un auto: todas las perillas y "
        "botones importantes estan juntos en un solo lugar para que sea facil ajustarlos.",
    )

    # 5.2 .env
    d.h2("5.2 El archivo .env - los secretos")
    d.p(
        "El .env guarda informacion sensible (como claves de acceso) y ajustes que "
        "cambian segun donde corras el proyecto. NUNCA se sube a internet ni se "
        "comparte, porque tiene secretos."
    )
    d.code(
        "FEATHERLESS_API_KEY=tu-clave-secreta\n"
        "FEATHERLESS_BASE_URL=https://api.featherless.ai/v1\n"
        "FEATHERLESS_MODEL_BASE=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16\n"
        "QDRANT_URL=http://localhost:6333\n"
        "QDRANT_COLLECTION=rag_doll_collection\n"
        "EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "El .env es como el diario secreto con candado: ahi guardas las llaves de tu "
        "casa. Solo lo tenes vos; no lo dejas tirado para que cualquiera lo vea.",
    )

    # 5.3 embeddings.py
    d.h2("5.3 embeddings.py - traductor a numeros")
    d.p(
        "Las computadoras no entienden palabras, entienden numeros. Este archivo "
        "convierte un texto en una lista de 384 numeros llamada <b>embedding</b> (o "
        "vector). Lo magico es que dos textos que significan cosas parecidas obtienen "
        "listas de numeros parecidas."
    )
    d.p(
        "Usa <b>FastEmbed</b>, una libreria liviana que funciona con ONNX (no necesita "
        "PyTorch ni una tarjeta grafica potente), ideal para servidores pequenos."
    )
    d.h3("Funciones que ofrece")
    d.bullets(
        [
            "<b>embed_text(texto):</b> traduce UN texto a su lista de numeros.",
            "<b>embed_texts(lista):</b> traduce MUCHOS textos de una sola vez (mas rapido).",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como darle a cada frase una 'huella digital' hecha de numeros. Las frases "
        "que hablan de lo mismo tienen huellas parecidas, asi la computadora puede "
        "saber cuales se parecen sin leer realmente.",
    )

    # 5.4 qdrant_store.py
    d.h2("5.4 qdrant_store.py - la biblioteca con superpoderes")
    d.p(
        "<b>Qdrant</b> es una base de datos especial para vectores (esas listas de "
        "numeros). Este archivo se encarga de todo lo relacionado con ella: conectarse, "
        "crear la coleccion, guardar textos y, sobre todo, buscar los mas parecidos."
    )
    d.h3("Funciones principales")
    d.bullets(
        [
            "<b>ensure_collection_exists():</b> crea la coleccion (384 dimensiones, distancia Cosine) si no existe.",
            "<b>upsert_documents(chunks):</b> guarda o actualiza fragmentos con su vector y su fuente.",
            "<b>search_similar(vector, top_k):</b> devuelve los textos mas parecidos a un vector.",
            "<b>count_points() / collection_info():</b> cuentan cuanta informacion hay guardada.",
            "<b>reset_collection():</b> borra todo y empieza de cero (solo con confirmacion).",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Qdrant es una biblioteca magica donde los libros no estan ordenados por orden "
        "alfabetico, sino por 'de que se parecen'. Cuando pedis algo, te trae al "
        "instante los libros que hablan de temas parecidos a lo que buscas.",
    )

    # 5.5 prompts.py
    d.h2("5.5 prompts.py - la personalidad de GIANA")
    d.p(
        "Aca vive el 'caracter' de GIANA: quien es, como habla y que reglas sigue. El "
        "texto mas importante se llama <b>SYSTEM_PROMPT</b> y le dice al modelo que es "
        "una guia de viajes calida y experta del geoparque, que use la informacion "
        "disponible y que sea honesta si no sabe algo."
    )
    d.p(
        "Esta escrito siguiendo buenas practicas de 'prompt engineering': identidad "
        "clara, instrucciones en positivo, tono natural y hasta ejemplos de como debe "
        "responder."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "prompts.py es el libreto de un actor: le dice a GIANA que personaje tiene que "
        "interpretar (una guia simpatica del geoparque) y como tiene que hablar para "
        "que siempre actue igual de bien.",
    )

    # 5.6 guardrails.py
    d.h2("5.6 guardrails.py - respuestas rapidas")
    d.p(
        "Algunas preguntas tienen siempre la misma respuesta (por ejemplo \"quien "
        "sos?\"). Para esas, no hace falta buscar ni molestar al modelo: este archivo "
        "las detecta y responde al toque. Tambien limpia la pregunta (quita tildes y "
        "signos) para compararla bien."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Son como las respuestas que ya te sabes de memoria. Si alguien te pregunta tu "
        "nombre, no necesitas pensar ni buscar: contestas al instante.",
    )

    # 5.7 formatting.py
    d.h2("5.7 formatting.py - ordenar la informacion")
    d.p(
        "Antes de hablar con el modelo, hay que ordenarle la informacion de forma "
        "prolija. Este archivo arma el 'paquete' final: pone los documentos "
        "encontrados arriba (entre etiquetas &lt;contexto&gt;) y la pregunta abajo, que "
        "es la mejor forma de que el modelo entienda."
    )
    d.p(
        "Tambien respeta el tope de caracteres (MAX_CONTEXT_CHARS) para no pasarse del "
        "tamano de memoria del modelo."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como ordenar tus apuntes antes de un examen: primero las hojas de estudio "
        "y al final la pregunta. Asi es mucho mas facil responder bien.",
    )

    # 5.8 retriever.py
    d.h2("5.8 retriever.py - el buscador")
    d.p(
        "Este archivo une dos piezas: toma tu pregunta, la convierte en numeros con "
        "embeddings.py y busca en Qdrant los fragmentos mas parecidos. Ademas filtra "
        "los resultados debiles (los que no se parecen lo suficiente) para que GIANA no "
        "use informacion que no viene al caso."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es el detective que recibe una pista (tu pregunta) y va a la biblioteca magica "
        "a traer solo los libros que de verdad sirven, dejando afuera los que no tienen "
        "nada que ver.",
    )

    # 5.9 ai_client_config.py
    d.h2("5.9 ai_client_config.py - el telefono al proveedor de IA")
    d.p(
        "El modelo de inteligencia artificial que escribe las respuestas vive en la "
        "nube (Featherless AI). Este archivo es el 'telefono' para hablar con el: le "
        "manda la personalidad + la informacion + la pregunta, y recibe la respuesta."
    )
    d.h3("Dos formas de hablar")
    d.bullets(
        [
            "<b>generate_answer(...):</b> espera la respuesta completa y la devuelve toda junta.",
            "<b>generate_answer_stream(...):</b> recibe la respuesta de a pedacitos, para "
            "mostrarla escribiendose en vivo (mas rapida de percibir).",
        ]
    )
    d.p(
        "Tambien prepara el modelo configurable, los parametros de generacion y las "
        "cabeceras seguras para hablar con el proveedor."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como llamar por telefono a un amigo muy sabio: le contas lo que necesitas y "
        "el te responde. Con el 'streaming', en vez de esperar a que termine de hablar, "
        "lo vas escuchando palabra por palabra.",
    )

    # 5.10 state.py
    d.h2("5.10 state.py - la mochila de datos")
    d.p(
        "Mientras la pregunta hace su viaje, va llevando una 'mochila' con datos: la "
        "pregunta original, la version limpia, los documentos encontrados, el contexto, "
        "la respuesta y posibles errores. Eso es el <b>GianaState</b>."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es la mochila del viajero: en cada parada del camino se guarda algo nuevo "
        "adentro, hasta que al final tiene todo lo necesario para dar la respuesta.",
    )

    # 5.11 graph.py
    d.h2("5.11 graph.py - el director de orquesta")
    d.p(
        "Este es el corazon del proyecto. Usando <b>LangGraph</b>, conecta todos los "
        "pasos (normalizar, respuesta fija, buscar, generar) en el orden correcto y "
        "hace que la mochila de datos pase por cada uno."
    )
    d.h3("Sus dos puertas de salida")
    d.bullets(
        [
            "<b>ask_giana(pregunta):</b> devuelve la respuesta completa de una vez.",
            "<b>stream_giana(pregunta):</b> devuelve la respuesta de a pedacitos (lo que usa la pantalla del chat).",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "graph.py es el director de orquesta: cada musico (cada archivo) sabe tocar su "
        "parte, pero el director marca el orden y el ritmo para que todo suene bien junto.",
    )

    # 5.12 __init__.py
    d.h2("5.12 __init__.py - la puerta de entrada")
    d.p(
        "Convierte la carpeta giana/ en un 'paquete' de Python y deja a mano las "
        "funciones mas usadas. Gracias a el, otros archivos pueden escribir "
        "simplemente: from giana import ask_giana, stream_giana."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es la puerta principal de la casa con un cartel que dice que hay adentro. Asi "
        "los visitantes saben por donde entrar y que pueden pedir.",
    )
    d.page_break()


# -------------------------------------------------------------------------
# 6. Ingesta
# -------------------------------------------------------------------------
def add_ingestion(d: Doc):
    d.h1("6. Componentes de ingesta (carpeta ingestion/)")
    d.p(
        "'Ingesta' es el proceso de meter documentos dentro de GIANA para que despues "
        "pueda usarlos al responder. Es como darle de comer informacion. Estos archivos "
        "se encargan de eso."
    )

    d.h2("6.1 extract.py - sacar el texto")
    d.p(
        "Toma un archivo (.txt, .md o .pdf) y le saca el texto puro. Para los PDF usa "
        "la libreria pypdf, que lee pagina por pagina. Funciona tanto con archivos del "
        "disco como con archivos subidos desde la pantalla."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como exprimir una naranja: agarra el archivo y saca solo el jugo (el texto), "
        "dejando de lado la cascara (el formato).",
    )

    d.h2("6.2 load_documents.py - leer la carpeta")
    d.p(
        "Recorre la carpeta data/documents/ (y sus subcarpetas), encuentra todos los "
        "archivos soportados y les saca el texto usando extract.py. Devuelve una lista "
        "ordenada con el texto, el nombre del archivo y su ubicacion."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es el ayudante que abre el cajon de los documentos, saca todos los papeles uno "
        "por uno y los apila prolijos para procesarlos.",
    )

    d.h2("6.3 chunk_text.py - cortar en pedacitos")
    d.p(
        "Un documento largo se corta en fragmentos chiquitos llamados <b>chunks</b> "
        "(por defecto de 900 caracteres, con 150 de solapamiento). Cortar ayuda a que "
        "la busqueda sea mas precisa, y el solapamiento evita partir una idea justo a "
        "la mitad."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es como cortar un chocolate grande en cuadraditos para compartir. Cada "
        "cuadradito (chunk) se disfruta mejor que tener que morder la barra entera.",
    )

    d.h2("6.4 ingest_to_qdrant.py - guardar todo")
    d.p("Este archivo junta todos los pasos de la ingesta, en orden:")
    d.steps(
        [
            "Toma los documentos cargados.",
            "Los corta en chunks con chunk_text.py.",
            "Convierte cada chunk en numeros con embeddings.py.",
            "Se asegura de que la coleccion exista en Qdrant.",
            "Guarda (upsert) todos los chunks con su vector y su fuente.",
        ]
    )
    d.p(
        "Se puede usar desde la consola (python -m ingestion.ingest_to_qdrant) o desde "
        "la pantalla visual start_ingest.py."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es el cocinero jefe que toma los ingredientes, los corta, los prepara y los "
        "guarda prolijos en la heladera (Qdrant) para que esten listos cuando hagan falta.",
    )
    d.page_break()


# -------------------------------------------------------------------------
# 7. Las pantallas
# -------------------------------------------------------------------------
def add_screens(d: Doc):
    d.h1("7. Las pantallas (app.py y start_ingest.py)")
    d.p(
        "Estas son las partes que vos ves y tocas. Estan hechas con <b>Streamlit</b>, "
        "una herramienta que convierte codigo Python en paginas web facilmente."
    )

    d.h2("app.py - la pantalla del chat")
    d.p(
        "Es la cara visible de GIANA. Muestra un titulo bonito con colores de las "
        "sierras, una barra lateral con informacion, y una caja para escribir tu "
        "pregunta. Cuando preguntas, llama a stream_giana(...) y muestra la respuesta "
        "escribiendose en vivo, junto con las fuentes que uso."
    )
    d.h3("Detalles que mejoran la experiencia")
    d.bullets(
        [
            "<b>Streaming:</b> la respuesta aparece palabra por palabra (se siente mas rapida).",
            "<b>Precarga del modelo:</b> calienta el traductor de numeros al abrir, para que la primera pregunta no tarde.",
            "<b>Historial:</b> recuerda lo que conversaron en la sesion.",
            "<b>Fuentes:</b> muestra de que documentos saco la informacion.",
        ]
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "app.py es el mostrador de atencion: es donde el visitante se acerca, hace su "
        "pregunta y recibe la respuesta con una sonrisa.",
    )

    d.h2("start_ingest.py - la pantalla del administrador")
    d.p(
        "Es un panel para la persona que administra GIANA. Sirve para subir documentos, "
        "ajustar el tamano de los chunks, ver cuanta informacion hay guardada y hasta "
        "probar busquedas. Tiene pestanas para subir archivos, usar una carpeta local, "
        "administrar la coleccion y probar."
    )
    d.box(
        "Imaginalo asi (para ninos)",
        "Es la cocina con vista al publico: ahi el encargado prepara y carga la "
        "informacion que despues GIANA usara para atender a los visitantes.",
    )
    d.page_break()


# -------------------------------------------------------------------------
# 8. Como usar GIANA
# -------------------------------------------------------------------------
def add_usage(d: Doc):
    d.h1("8. Como usar GIANA (guia practica)")

    d.h2("Paso 1: preparar el entorno")
    d.p("Una sola vez, instala las librerias necesarias dentro del entorno virtual:")
    d.code(
        "# Crear y activar el entorno (si no existe)\n"
        "python -m venv venv\n"
        "venv\\Scripts\\activate\n\n"
        "# Instalar las dependencias\n"
        "pip install -r requirements.txt"
    )

    d.h2("Paso 2: configurar el .env")
    d.p(
        "Crea (o edita) el archivo .env con tu clave de Featherless y la direccion de "
        "Qdrant. Mira la tabla de configuracion de la seccion 9 para saber que poner."
    )

    d.h2("Paso 3: cargar documentos (ingesta)")
    d.p("Pone tus archivos del geoparque en data/documents/ y luego, o bien:")
    d.bullets(
        [
            "<b>Desde la consola:</b> python -m ingestion.ingest_to_qdrant",
            "<b>Desde la pantalla visual:</b> streamlit run start_ingest.py",
        ]
    )

    d.h2("Paso 4: chatear con GIANA")
    d.p("Levanta la pantalla del chat y empeza a preguntar:")
    d.code("streamlit run app.py")
    d.p(
        "Se abrira en tu navegador. Escribi una pregunta como \"que puedo hacer un fin "
        "de semana en Minas?\" y GIANA te respondera."
    )
    d.box(
        "Consejo (para ninos)",
        "Es como armar un juguete: primero juntas las piezas (instalar), despues le "
        "pones las pilas (configurar), lo cargas de informacion (ingesta) y recien ahi "
        "lo prendes para jugar (chatear).",
    )
    d.page_break()


# -------------------------------------------------------------------------
# 9. Tabla de configuracion
# -------------------------------------------------------------------------
def add_config_table(d: Doc):
    d.h1("9. Tabla de configuracion (.env)")
    d.p(
        "Estas son las variables que podes ajustar. Las que no pongas, usan un valor "
        "por defecto razonable."
    )
    d.kv_table(
        ["Variable", "Para que sirve"],
        [
            ["FEATHERLESS_API_KEY", "Tu clave secreta para usar Featherless AI. Obligatoria."],
            ["FEATHERLESS_BASE_URL", "Direccion del servicio. https://api.featherless.ai/v1."],
            ["FEATHERLESS_MODEL_BASE", "Modelo que responde a las personas."],
            ["FEATHERLESS_MODEL_TOOLS", "Modelo reservado para futuros nodos con herramientas."],
            ["FEATHERLESS_MODEL_FALLBACK", "Modelo de respaldo opcional; vacio significa sin respaldo."],
            ["AI_TEMPERATURE", "Creatividad del modelo. Bajo = mas estable. Por defecto 0.2."],
            ["AI_MAX_TOKENS", "Maximo de tokens generados. Por defecto 2048."],
            ["AI_TOP_P", "Diversidad de generacion. Por defecto 0.9."],
            ["GIANA_APP_NAME", "Nombre enviado al proveedor para identificar la aplicacion."],
            ["GIANA_APP_URL", "URL publica opcional enviada como HTTP-Referer."],
            ["QDRANT_URL", "Direccion de la base de datos vectorial. Por defecto http://localhost:6333."],
            ["QDRANT_API_KEY", "Clave de Qdrant (solo si usas Qdrant Cloud). Puede ir vacia en local."],
            ["QDRANT_COLLECTION", "Nombre de la coleccion donde se guardan los textos."],
            ["EMBEDDING_MODEL", "Modelo que convierte texto en numeros (384 dimensiones)."],
            ["EMBEDDING_VECTOR_SIZE", "Tamano del vector. Debe ser 384 para el modelo por defecto."],
            ["TOP_K", "Cuantos fragmentos recuperar por pregunta. Por defecto 8."],
            ["SCORE_THRESHOLD", "Similitud minima (0 a 1) para usar un fragmento. Por defecto 0.30."],
            ["MAX_CONTEXT_CHARS", "Maximo de caracteres de contexto al modelo. Por defecto 24000."],
        ],
    )
    d.page_break()


# -------------------------------------------------------------------------
# 10. Glosario
# -------------------------------------------------------------------------
def add_glossary(d: Doc):
    d.h1("10. Glosario para curiosos")
    d.kv_table(
        ["Palabra", "Que significa (facil)"],
        [
            ["RAG", "Tecnica de 'buscar y despues responder' usando informacion real."],
            ["Embedding / Vector", "Una lista de numeros que representa el significado de un texto."],
            ["Qdrant", "Base de datos que guarda vectores y encuentra los mas parecidos."],
            ["Chunk", "Un pedacito de un documento largo."],
            ["Coleccion", "El conjunto de todos los chunks guardados en Qdrant."],
            ["LLM", "Modelo grande de lenguaje: la IA que escribe las respuestas."],
            ["Prompt", "Las instrucciones y el mensaje que se le da al modelo."],
            ["Token", "Un pedacito de palabra; la IA mide su memoria en tokens."],
            ["Streaming", "Mostrar la respuesta de a poco, palabra por palabra."],
            ["LangGraph", "Herramienta para conectar pasos en un flujo ordenado."],
            ["Streamlit", "Herramienta para crear paginas web con Python facilmente."],
            ["Ingesta", "El proceso de cargar documentos dentro de GIANA."],
            ["Embeddings model", "El modelo que crea los vectores (aca, MiniLM multilingue)."],
            [".env", "Archivo con secretos y ajustes que no se comparte."],
        ],
    )
    d.page_break()


# -------------------------------------------------------------------------
# 11. Problemas comunes
# -------------------------------------------------------------------------
def add_troubleshooting(d: Doc):
    d.h1("11. Problemas comunes y soluciones")
    d.kv_table(
        ["Sintoma", "Posible solucion"],
        [
            [
                "GIANA dice que no puede generar respuestas",
                "Revisa que FEATHERLESS_API_KEY este bien escrita en el .env.",
            ],
            [
                "No encuentra informacion / responde generico",
                "Asegurate de haber hecho la ingesta de documentos (seccion 8, paso 3).",
            ],
            [
                "Error al conectar con Qdrant",
                "Verifica que Qdrant este corriendo y que QDRANT_URL sea correcta.",
            ],
            [
                "La primera respuesta tarda mucho",
                "Es normal: se carga el modelo de embeddings. La app lo precarga al abrir.",
            ],
            [
                "Las respuestas tardan demasiado",
                "Revisa el modelo y los limites de tu plan de Featherless AI.",
            ],
            [
                "Se ve 'Pensando...' y no avanza",
                "Reinicia Streamlit por completo (Ctrl+C y volver a 'streamlit run app.py').",
            ],
            [
                "Cambie un documento y GIANA no lo nota",
                "Volve a ejecutar la ingesta para actualizar la informacion en Qdrant.",
            ],
        ],
    )
    d.spacer(10)
    d.p(
        "<b>Y eso es todo!</b> Ahora conoces cada pieza de GIANA, que hace y como "
        "usarla. Que disfrutes ayudando a la gente a descubrir el Geoparque Manantiales "
        "Serranos."
    )


# -------------------------------------------------------------------------
# Armado final
# -------------------------------------------------------------------------
def main() -> None:
    styles = build_styles()
    d = Doc(styles)

    add_cover(d)
    add_toc(d)
    add_intro(d)
    add_rag(d)
    add_map(d)
    add_journey(d)
    add_brain(d)
    add_ingestion(d)
    add_screens(d)
    add_usage(d)
    add_config_table(d)
    add_glossary(d)
    add_troubleshooting(d)

    doc = build_document()
    doc.build(d.flow)
    print(f"PDF generado en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
