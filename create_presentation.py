"""Genera la presentazione PowerPoint di 20 slide del progetto MNIST."""

import csv
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_DIR = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_DIR / "report"
OUTPUT = REPORT_DIR / "Progetto_MNIST_Autoencoder_RProp.pptx"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"
FINAL_TABLE = PROJECT_DIR / "results" / "final_table.csv"
AE_TABLE = PROJECT_DIR / "results" / "autoencoder_comparison.csv"
COMBINED_TABLE = PROJECT_DIR / "results" / "campaigns" / "combined_comparison.csv"

# Palette sobria e adatta a una presentazione accademica.
NAVY = RGBColor(27, 45, 67)
TEAL = RGBColor(38, 125, 133)
CORAL = RGBColor(219, 110, 78)
GOLD = RGBColor(223, 177, 92)
INK = RGBColor(38, 44, 50)
MID = RGBColor(105, 115, 125)
LIGHT = RGBColor(242, 244, 245)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(73, 135, 108)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def add_text(slide, text, left, top, width, height, size=18, bold=False,
             color=INK, align=PP_ALIGN.LEFT, font="Aptos", valign=MSO_ANCHOR.TOP):
    """Crea una casella di testo con dimensioni controllate."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = font
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    paragraph.alignment = align
    return box


def add_bullets(slide, bullets, left, top, width, height, size=16, color=INK,
                bullet_color=None, spacing=7):
    """Aggiunge una lista compatta con uno stile leggibile."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.margin_top = 0
    frame.margin_bottom = 0
    for i, item in enumerate(bullets):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        paragraph.space_after = Pt(spacing)
        paragraph.text = "• " + paragraph.text
    return box


def add_title(slide, title, subtitle=None, number=None):
    """Disegna titolo, sottotitolo discreto e numero di slide."""
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE

    # Banda superiore per dare continuità accademica alle 20 slide.
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    band.fill.solid()
    band.fill.fore_color.rgb = TEAL
    band.line.fill.background()

    add_text(slide, title, 0.65, 0.42, 11.8, 0.65, size=28, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, subtitle, 0.67, 1.02, 11.7, 0.42, size=12, color=MID)

    if number is not None:
        add_text(slide, f"{number:02d}", 12.15, 6.92, 0.55, 0.28, size=10,
                 bold=True, color=MID, align=PP_ALIGN.RIGHT)


def add_footer(slide, text="MNIST · Autoencoder · RProp"):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.05), Inches(11.7), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(210, 215, 218)
    line.line.fill.background()
    add_text(slide, text, 0.65, 7.10, 5.0, 0.22, size=8, color=MID)


def add_metric_card(slide, left, top, width, value, label, accent=TEAL):
    """Carta compatta per un dato numerico."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                  Inches(left), Inches(top), Inches(width), Inches(1.05))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.fill.background()
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                 Inches(left), Inches(top), Inches(0.07), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    add_text(slide, value, left + 0.22, top + 0.13, width - 0.35, 0.38,
             size=20, bold=True, color=NAVY)
    add_text(slide, label, left + 0.22, top + 0.58, width - 0.35, 0.32,
             size=10, color=MID)


def add_image_fit(slide, path, left, top, width, height):
    """Inserisce un'immagine mantenendo proporzioni e area assegnata."""
    if not path.exists():
        return
    im = Image.open(path)
    iw, ih = im.size
    ratio = iw / ih
    box_ratio = width / height
    if ratio > box_ratio:
        used_h = width / ratio
        used_top = top + (height - used_h) / 2
        slide.shapes.add_picture(str(path), Inches(left), Inches(used_top), width=Inches(width))
    else:
        used_w = height * ratio
        used_left = left + (width - used_w) / 2
        slide.shapes.add_picture(str(path), Inches(used_left), Inches(top), height=Inches(height))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ================================================================
# SLIDE 1 — Copertina
# ================================================================
slide = prs.slides.add_slide(blank)
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = NAVY
band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.16))
band.fill.solid(); band.fill.fore_color.rgb = CORAL; band.line.fill.background()
add_text(slide, "MNIST: Autoencoder e RProp", 0.78, 1.35, 11.6, 1.10,
         size=38, bold=True, color=WHITE)
add_text(slide, "Studio comparativo di rappresentazioni latenti e classificazione supervisionata",
         0.82, 2.48, 10.9, 0.70, size=20, color=RGBColor(205, 218, 224))
add_text(slide, "Corso: Neural Network e Deep Learning", 0.82, 4.10, 6.2, 0.36,
         size=15, color=WHITE)
add_text(slide, "Project presentation · 20 slide", 0.82, 4.50, 6.2, 0.36,
         size=15, color=RGBColor(205, 218, 224))
add_text(slide, "Dataset MNIST · 30.000 campioni · 5 rappresentazioni · 30 classificatori",
         0.82, 5.52, 11.2, 0.38, size=13, color=RGBColor(205, 218, 224))

# ================================================================
# SLIDE 2 — La traccia
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Obiettivo della traccia", "Dal task teorico al protocollo sperimentale", 2)
add_bullets(slide, [
    "Usare immagini MNIST raw come input di un problema di classificazione a C = 10 classi.",
    "Costruire cinque autoencoder con uno hidden layer di dimensioni m = 25, 50, 75, 100, 125.",
    "Usare E_h(x) come rappresentazione latente e addestrare un classificatore shallow.",
    "Applicare RProp in modalità batch e studiare convergenza ed accuracy sul test set.",
], 0.75, 1.55, 6.2, 3.8, size=17)
add_metric_card(slide, 7.45, 1.52, 2.15, "20.000", "training", TEAL)
add_metric_card(slide, 9.85, 1.52, 2.15, "5.000", "validation", GOLD)
add_metric_card(slide, 7.45, 2.85, 2.15, "5.000", "test", CORAL)
add_metric_card(slide, 9.85, 2.85, 2.15, "30.000", "campioni totali", NAVY)
add_footer(slide)

# ================================================================
# SLIDE 3 — Contesto del corso
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Dove si colloca il progetto nel corso", "Supervised learning, shallow network, feature extraction e learning dynamics", 3)
add_bullets(slide, [
    "Il classificatore realizza una funzione x → ŷ: 784→64→10.",
    "Il target è una codifica one-hot delle dieci cifre di MNIST.",
    "La rete minimizza una funzione d’errore, qui cross-entropy.",
    "Le variabili che cambiano sono pesi e bias; l’hardware modifica solo velocità e memoria.",
], 0.75, 1.55, 5.65, 4.7, size=16)
add_text(slide, "Dal corso", 6.75, 1.55, 2.2, 0.35, size=16, bold=True, color=TEAL)
add_bullets(slide, [
    "Problem: classificazione a 10 classi.",
    "Dataset: coppie supervisionate (x, t).",
    "Rete: feed-forward shallow.",
    "Feature extraction: autoencoder non supervisionato.",
    "Learning: RProp in modalità batch.",
    "Generalizzazione: training / validation / test.",
], 6.75, 2.05, 5.6, 4.25, size=16)
add_footer(slide)

# ================================================================
# SLIDE 4 — Dataset MNIST
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Il dataset MNIST", "Immagini 28×28 normalizzate e appiattite", 4)
add_image_fit(slide, PROJECT_DIR / "samples.png", 0.75, 1.55, 5.15, 4.55)
add_bullets(slide, [
    "60.000 immagini nel training set ufficiale.",
    "10.000 immagini nel test set ufficiale.",
    "Ogni immagine è 28×28: 784 feature in forma vettoriale.",
    "Pixel normalizzati nell’intervallo [0,1].",
    "Etichette discrete 0–9 e codifica one-hot per il training.",
], 6.35, 1.55, 5.95, 4.25, size=16)
add_footer(slide)

# ================================================================
# SLIDE 5 — Split
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Split 20.000 / 5.000 / 5.000", "Suddivisione stratificata, disgiunta e riproducibile", 5)
add_metric_card(slide, 0.75, 1.58, 3.4, "20.000", "Training · aggiornamento pesi", TEAL)
add_metric_card(slide, 4.95, 1.58, 3.4, "5.000", "Validation · early stopping", GOLD)
add_metric_card(slide, 9.15, 1.58, 3.4, "5.000", "Test · valutazione finale", CORAL)
add_bullets(slide, [
    "Training e validation: estratti dal train ufficiale.",
    "Test: estratto dal test ufficiale MNIST, quindi disgiunto per fonte.",
    "Seed fisso 42; indici originali salvati.",
    "Stratificazione preserva la distribuzione delle dieci cifre.",
    "Il test non partecipa alla selezione dei pesi né degli iperparametri.",
], 1.05, 3.35, 11.0, 2.65, size=16)
add_footer(slide)

# ================================================================
# SLIDE 6 — Pipeline generale
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Pipeline complessiva del progetto", "Dai pixel grezzi alle rappresentazioni e alla classificazione", 6)
steps = [
    ("1", "MNIST", "784 pixel"),
    ("2", "Encoder", "m feature"),
    ("3", "Classificatore", "64 neuroni"),
    ("4", "Softmax logic", "10 classi"),
    ("5", "Test finale", "accuracy"),
]
for i, (num, title, sub) in enumerate(steps):
    left = 0.55 + i * 2.53
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(2.05), Inches(2.05), Inches(1.55))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT; shape.line.fill.background()
    add_text(slide, num, left + 0.12, 2.20, 0.35, 0.30, size=12, bold=True, color=CORAL)
    add_text(slide, title, left + 0.12, 2.60, 1.75, 0.34, size=16, bold=True, color=NAVY)
    add_text(slide, sub, left + 0.12, 3.05, 1.75, 0.28, size=11, color=MID)
    if i < len(steps) - 1:
        add_text(slide, "→", left + 2.10, 2.58, 0.35, 0.35, size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_bullets(slide, [
    "Autoencoder non supervisionato: target = input.",
    "Classificazione supervisionata: target = classe 0–9.",
    "La pipeline evita che il test influenzi encoder, stopping o iperparametri.",
], 1.05, 4.35, 11.2, 1.65, size=16)
add_footer(slide)

# ================================================================
# SLIDE 7 — Autoencoder
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Autoencoder: apprendimento self-supervised", "Compressione e ricostruzione delle immagini", 7)
add_bullets(slide, [
    "Input x: immagine MNIST normalizzata 784-dimensionale.",
    "Encoder: z = E(x) ∈ R^m con m = 25, 50, 75, 100, 125.",
    "Decoder: ŷ = D(z) ∈ R^784.",
    "Obiettivo: ŷ ≈ x, cioè ricostruire ogni pixel.",
    "Il valore latente è una nuova rappresentazione delle caratteristiche salienti.",
], 0.75, 1.55, 6.0, 4.7, size=16)
add_text(slide, "784", 7.20, 2.10, 1.0, 0.32, size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "→", 8.20, 2.10, 0.50, 0.32, size=24, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_text(slide, "m", 8.75, 2.10, 1.0, 0.32, size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "→", 9.75, 2.10, 0.50, 0.32, size=24, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_text(slide, "784", 10.25, 2.10, 1.0, 0.32, size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "Encoder · bottleneck · Decoder", 7.15, 2.95, 4.8, 0.38,
         size=13, bold=True, color=MID, align=PP_ALIGN.CENTER)
add_text(slide, "Loss: MSE sui 784 pixel", 7.15, 3.62, 4.8, 0.52,
         size=19, bold=True, color=CORAL, align=PP_ALIGN.CENTER)
add_footer(slide)

# ================================================================
# SLIDE 8 — Architetture AE
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Le cinque architetture degli autoencoder", "Uno schema comune, una dimensione latente diversa", 8)
headers = ["m", "Encoder", "Decoder", "Parametri circa"]
rows = [(25, "784→25", "25→784", "40.009"), (50, "784→50", "50→784", "79.234"),
        (75, "784→75", "75→784", "118.459"), (100, "784→100", "100→784", "157.684"),
        (125, "784→125", "125→784", "196.909")]
left, top, widths = 0.85, 1.55, [1.2, 2.6, 2.6, 3.2]
heights = [0.48] + [0.72] * 5
x = left
for j, h in enumerate(headers):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(top), Inches(widths[j]), Inches(0.48))
    shape.fill.solid(); shape.fill.fore_color.rgb = NAVY; shape.line.fill.background()
    add_text(slide, h, x + 0.08, top + 0.10, widths[j] - 0.16, 0.25, size=12, bold=True, color=WHITE,
             align=PP_ALIGN.CENTER)
    x += widths[j]
x = left
for i, row in enumerate(rows):
    y = top + 0.48 + i * 0.72
    x = left
    for j, val in enumerate(row):
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(widths[j]), Inches(0.72))
        shape.fill.solid(); shape.fill.fore_color.rgb = WHITE if i % 2 == 0 else LIGHT
        shape.line.color.rgb = RGBColor(215, 219, 222)
        add_text(slide, str(val), x + 0.08, y + 0.20, widths[j] - 0.16, 0.28,
                 size=13, bold=(j == 0), color=NAVY, align=PP_ALIGN.CENTER)
        x += widths[j]
add_bullets(slide, [
    "La non linearità è sigmoide sia nell’encoder sia nel decoder.",
    "m è il collo di bottiglia; maggiore m significa meno compressione.",
    "L’invarianza della feature extraction è mantenuta per confrontare solo m.",
], 0.95, 5.82, 11.4, 0.88, size=12)
add_footer(slide)

# ================================================================
# SLIDE 9 — Training AE
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Addestramento degli autoencoder", "RProp batch con monitoraggio train/validation", 9)
add_bullets(slide, [
    "Input: training set 20.000 immagini.",
    "Loss: MSE media sui 784 pixel ricostruiti.",
    "Aggiornamento: RProp su tutto il training set per epoca.",
    "Validation: usata solo per monitorare generalizzazione e scegliere il checkpoint.",
    "Early stopping: 100 epoche di pazienza; miglioramento relativo minimo 0,1%.",
    "Limite di sicurezza: 10.000 epoche.",
], 0.75, 1.55, 6.2, 4.8, size=16)
add_text(slide, "RProp", 7.45, 1.65, 4.8, 0.45, size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_bullets(slide, [
    "Δ0 = 0.01",
    "η− = 0.5, η+ = 1.2",
    "Δmin = 10⁻⁶, Δmax = 50",
    "Il passo è adattato peso per peso.",
    "Lo stesso protocollo per tutti gli m e tutti i seed.",
], 7.45, 2.25, 4.65, 3.55, size=16)
add_footer(slide)

# ================================================================
# SLIDE 10 — Risultati AE
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Risultati degli autoencoder", "MSE valida come misura della ricostruzione", 10)
add_image_fit(slide, FIGURES_DIR / "ae_mse_vs_m.png", 0.75, 1.50, 6.1, 4.55)
rows_ae = read_csv(AE_TABLE)
left, top = 7.12, 1.55
add_text(slide, "MSE su validation / test", left, top - 0.38, 5.3, 0.30, size=14, bold=True, color=NAVY)
for i, r in enumerate(rows_ae):
    y = top + i * 0.82
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(y), Inches(5.25), Inches(0.68))
    shape.fill.solid(); shape.fill.fore_color.rgb = WHITE if i % 2 == 0 else LIGHT; shape.line.fill.background()
    add_text(slide, f"m={r['m']}", left + 0.18, y + 0.16, 0.85, 0.25, size=13, bold=True, color=NAVY)
    add_text(slide, f"val {float(r['val_mse']):.5f}  |  test {float(r['test_mse']):.5f}",
             left + 1.05, y + 0.16, 3.75, 0.25, size=12, color=INK)
add_text(slide, "Più m → più informazione latente → MSE più bassa",
         left, 5.75, 5.25, 0.55, size=13, bold=True, color=CORAL, align=PP_ALIGN.CENTER)
add_footer(slide)

# ================================================================
# SLIDE 11 — Ricostruzioni
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Capacità ricostruttiva", "Le rappresentazioni più grandi conservano più dettagli", 11)
add_image_fit(slide, FIGURES_DIR / "ae_reconstructions_test.png", 0.55, 1.50, 8.10, 4.65)
add_bullets(slide, [
    "m=25 comprime fortemente ma mantiene la forma generale.",
    "m=125 ricostruisce più contorni e dettagli.",
    "Tutti gli encoder sono stati valutati sui pesi della best epoch.",
    "La MSE diminuisce da circa 0.0188 a 0.0020 su validation.",
], 8.85, 1.62, 3.85, 4.35, size=15)
add_footer(slide)

# ================================================================
# SLIDE 12 — Rappresentazioni latenti
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Estrazione delle rappresentazioni", "15 matrici di feature pronte per i classificatori", 12)
add_text(slide, "PER OGNI ENCODER", 0.75, 1.55, 2.5, 0.30, size=12, bold=True, color=TEAL)
add_bullets(slide, [
    "X_train: 20.000 × m",
    "X_val: 5.000 × m",
    "X_test: 5.000 × m",
    "Label associate invariate.",
], 0.75, 2.05, 3.2, 3.7, size=18)
add_metric_card(slide, 4.55, 1.55, 2.35, "25–125", "dimensione latente", TEAL)
add_metric_card(slide, 7.15, 1.55, 2.35, "15", "matrici totali", GOLD)
add_metric_card(slide, 9.75, 1.55, 2.35, "3", "split per encoder", CORAL)
add_bullets(slide, [
    "Le feature sono generate dai checkpoint di validation.",
    "Il test resta separato e viene usato solo al termine.",
    "La baseline raw usa direttamente i 784 pixel.",
], 4.55, 3.22, 7.55, 2.40, size=16)
add_footer(slide)

# ================================================================
# SLIDE 13 — Classificatore
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Architettura del classificatore", "Una rete shallow con hidden layer da 64 neuroni", 13)
add_bullets(slide, [
    "Input: m feature oppure 784 pixel nel caso raw.",
    "Hidden layer: 64 neuroni con sigmoide.",
    "Output: 10 logits, uno per ciascuna cifra.",
    "Uscita finale: argmax per assegnare la classe.",
    "Stessa architettura per ogni rappresentazione.",
], 0.75, 1.55, 5.95, 4.65, size=16)
add_text(slide, "784 / m", 7.20, 2.05, 1.35, 0.32, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "→", 8.55, 2.05, 0.40, 0.32, size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_text(slide, "64 sigmoid", 8.95, 2.05, 1.55, 0.32, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "→", 10.50, 2.05, 0.40, 0.32, size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
add_text(slide, "10 logits", 10.90, 2.05, 1.25, 0.32, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
add_text(slide, "Cross-EntropyLoss", 7.15, 3.15, 5.0, 0.50,
         size=21, bold=True, color=CORAL, align=PP_ALIGN.CENTER)
add_text(slide, "Softmax applicata da PyTorch nella loss", 7.15, 3.75, 5.0, 0.35,
         size=12, color=MID, align=PP_ALIGN.CENTER)
add_footer(slide)

# ================================================================
# SLIDE 14 — Loss e softmax
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Da logits a probabilità", "Cross-entropy e regola di decisione", 14)
add_text(slide, "Nel corso", 0.78, 1.55, 2.0, 0.35, size=16, bold=True, color=TEAL)
add_bullets(slide, [
    "L’obiettivo è stimare P(C_i | x).",
    "La softmax trasforma i dieci logits in valori positivi normalizzati.",
    "La cross-entropy misura la distanza fra probabilità predette e target one-hot.",
], 0.78, 2.05, 5.85, 3.45, size=16)
add_text(slide, "Nel progetto", 7.15, 1.55, 2.0, 0.35, size=16, bold=True, color=CORAL)
add_bullets(slide, [
    "CrossEntropyLoss riceve logits e label intere.",
    "Nessuna softmax esplicita nell’output della rete.",
    "Decisione: argmax sul vettore delle 10 probabilità/logit.",
    "Accuracy: quota di predizioni corrette.",
], 7.15, 2.05, 5.15, 3.45, size=16)
add_footer(slide)

# ================================================================
# SLIDE 15 — RProp classificatore
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "RProp nel classificatore", "Batch learning con passi adattivi per peso", 15)
add_bullets(slide, [
    "Batch: il gradiente è calcolato su tutto il training set.",
    "Un aggiornamento per epoca.",
    "Ogni peso mantiene il proprio passo Δij.",
    "Stesso segno del gradiente → incremento del passo.",
    "Cambio di segno → riduzione del passo.",
], 0.75, 1.55, 6.1, 4.55, size=16)
add_text(slide, "Impostazioni", 7.05, 1.55, 2.0, 0.35, size=16, bold=True, color=TEAL)
add_bullets(slide, [
    "Δ0 = 0.01",
    "η− = 0.5",
    "η+ = 1.2",
    "Δmin = 10⁻⁶",
    "Δmax = 50",
], 7.05, 2.05, 4.75, 3.15, size=17)
add_footer(slide)

# ================================================================
# SLIDE 16 — Early stopping
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Protocollo di early stopping", "Miglior validation loss; patience relativa", 16)
add_metric_card(slide, 0.75, 1.55, 3.45, "100", "epoche di pazienza", GOLD)
add_metric_card(slide, 4.95, 1.55, 3.45, "0,1%", "miglioramento relativo minimo", CORAL)
add_metric_card(slide, 9.15, 1.55, 3.45, "10.000", "limite massimo", NAVY)
add_bullets(slide, [
    "Metriche train e validation registrate ad ogni epoca.",
    "Checkpoint: validation loss assoluta più bassa.",
    "Patience: conta epoche senza miglioramento relativo significativo.",
    "Accuracy salvata ma non usata per scegliere il checkpoint.",
    "Test misurato una sola volta sui pesi del best checkpoint.",
], 0.95, 3.45, 11.3, 2.55, size=16)
add_footer(slide)

# ================================================================
# SLIDE 17 — Seed e campagne
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Robustezza sperimentale", "Cinque seed per sei configurazioni: 30 classificatori", 17)
config = ["raw", "m25", "m50", "m75", "m100", "m125"]
left = 0.75
top = 1.75
for i, name in enumerate(config):
    row = i // 3
    col = i % 3
    x = left + col * 4.05
    y = top + row * 1.72
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(3.55), Inches(1.30))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT if i % 2 == 0 else RGBColor(235, 241, 242)
    shape.line.fill.background()
    add_text(slide, name, x + 0.18, y + 0.18, 1.15, 0.30, size=16, bold=True, color=NAVY)
    add_text(slide, "5 seed", x + 2.25, y + 0.18, 1.0, 0.30, size=13, bold=True, color=CORAL, align=PP_ALIGN.RIGHT)
    add_text(slide, "64 hidden · 10 output", x + 0.18, y + 0.65, 3.05, 0.30, size=12, color=MID)
add_bullets(slide, [
    "Media e deviazione standard evitano di basarsi su un solo training.",
    "Fabio: CPU; Yegor: RTX 3080 CUDA.",
    "Il confronto delle feature latenti richiede feature uguali; il raw è direttamente appaiabile.",
], 0.95, 5.35, 11.3, 1.05, size=13)
add_footer(slide)

# ================================================================
# SLIDE 18 — Risultati classificatori
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Risultati dei classificatori", "Media ± deviazione standard sui cinque seed", 18)
add_image_fit(slide, FIGURES_DIR / "clf_test_accuracy.png", 0.55, 1.48, 7.15, 4.85)
final_table = read_csv(FINAL_TABLE)
left = 7.95
top = 1.50
add_text(slide, "Test accuracy", left, top - 0.35, 4.7, 0.30, size=14, bold=True, color=NAVY)
for i, r in enumerate(final_table):
    y = top + i * 0.78
    label = "raw" if r["representation"] == "raw" else r["representation"]
    acc = 100 * float(r["test_accuracy_mean"])
    std = 100 * float(r["test_accuracy_std"])
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(y), Inches(4.55), Inches(0.64))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE; shape.line.fill.background()
    add_text(slide, label, left + 0.16, y + 0.14, 0.82, 0.24, size=12, bold=True, color=NAVY)
    add_text(slide, f"{acc:.2f}% ± {std:.2f}", left + 1.18, y + 0.14, 2.75, 0.24,
             size=12, bold=True, color=CORAL if label == "m50" else INK)
add_footer(slide)

# ================================================================
# SLIDE 19 — Cross-PC
# ================================================================
slide = prs.slides.add_slide(blank)
add_title(slide, "Confronto Fabio / Yegor", "Baseline appaiata; feature latenti da verificare", 19)
add_metric_card(slide, 0.75, 1.55, 3.45, "31.2", "epoche raw, entrambi", TEAL)
add_metric_card(slide, 4.95, 1.55, 3.45, "95.30%", "Yegor m50", GOLD)
add_metric_card(slide, 9.15, 1.55, 3.45, "95.25%", "Fabio m50", CORAL)
add_bullets(slide, [
    "Split MNIST: identico fra i due PC.",
    "I cinque checkpoint degli encoder: impronte identiche.",
    "Il confronto raw è controllato, perché usa gli stessi 784 pixel.",
    "Le feature latenti differiscono nelle cinque impronte; per m rimane un confronto separato.",
    "Yegor usa RTX 3080/CUDA; Fabio ha effettuato i run su CPU.",
    "Questa differenza può influenzare tempi ed emplicità della convergenza.",
], 0.95, 3.35, 11.3, 2.70, size=15)
add_footer(slide)

# ================================================================
# SLIDE 20 — Conclusioni
# ================================================================
slide = prs.slides.add_slide(blank)
slide.background.fill.solid(); slide.background.fill.fore_color.rgb = NAVY
band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.16))
band.fill.solid(); band.fill.fore_color.rgb = CORAL; band.line.fill.background()
add_text(slide, "Conclusioni", 0.75, 0.75, 11.0, 0.55, size=30, bold=True, color=WHITE)
add_bullets(slide, [
    "Il progetto copre il flusso completo: dati, autoencoder, feature, classificatore, early stopping e test.",
    "m=50 è il miglior compromesso nei risultati principali: circa 95,25% su Fabio e 95,30% su Yegor.",
    "La baseline raw raggiunge circa 93,96%: l’encoding offre un miglioramento limitato ma ripetibile.",
    "Dimensioni più alte non garantiscono automaticamente migliore classificazione.",
    "Il protocollo multi-seed aumenta la solidità rispetto a un singolo training.",
    "Limite principale: feature latenti differenti tra i PC; per un confronto hardware perfetto occorre condividere gli array.",
], 0.75, 1.55, 11.85, 4.40, size=17, color=WHITE)
add_text(slide, "Obiettivo raggiunto: confronto metodologico rigido, riproducibile e supportato da dati.",
         0.75, 6.25, 11.85, 0.55, size=17, bold=True, color=RGBColor(205, 218, 224), align=PP_ALIGN.CENTER)

# Proprietà documento
prs.core_properties.title = "MNIST: Autoencoder e RProp"
prs.core_properties.subject = "Progetto di Neural Networks – 20 slide"
prs.core_properties.author = ""
prs.core_properties.keywords = "MNIST, Autoencoder, RProp, Neural Networks, Classification"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
prs.save(OUTPUT)
print(OUTPUT)
