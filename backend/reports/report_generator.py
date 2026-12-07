"""Gerador de relatórios individuais em PDF e exportação tabular CSV."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    APP_NAME,
    APP_SUBTITLE,
    REPORTS_DIR,
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    load_qc_settings,
)


def _status_color(status: str) -> colors.Color:
    if status == STATUS_APPROVED:
        return colors.HexColor("#10B981")
    if status == STATUS_REJECTED:
        return colors.HexColor("#EF4444")
    if status == STATUS_INDETERMINATE:
        return colors.HexColor("#F59E0B")
    return colors.HexColor("#00579D")


def _fit_rl_image(image_path: str | Path, max_w: float, max_h: float) -> RLImage | Paragraph:
    p = Path(image_path)
    if not p.is_file():
        return Paragraph("<i>Imagem não disponível em disco</i>", getSampleStyleSheet()["Normal"])
    try:
        with PILImage.open(p) as im:
            iw, ih = im.size
        ratio = min(max_w / max(1, iw), max_h / max(1, ih))
        return RLImage(str(p), width=iw * ratio, height=ih * ratio)
    except Exception:
        return Paragraph("<i>Erro ao carregar imagem</i>", getSampleStyleSheet()["Normal"])


def generate_inspection_pdf(
    inspection: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Gera relatório técnico individual em PDF de uma inspeção."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    insp_id = inspection["inspection_id"]
    pdf_path = Path(output_path) if output_path else REPORTS_DIR / f"relatorio_{insp_id}.pdf"
    settings = load_qc_settings()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"{APP_NAME} - Relatório {insp_id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SVTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "SVSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#CBD5E1"),
    )
    section_style = ParagraphStyle(
        "SVSection",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#003B6F"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "SVBody",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#1E293B"),
        leading=13,
    )

    elements: list[Any] = []
    avail_w = A4[0] - 30 * mm

    # Cabeçalho industrial
    header_tbl = Table(
        [
            [
                Paragraph(f"<b>{APP_NAME}</b> — Relatório Individual de Inspeção", title_style),
                Paragraph(
                    f"<b>Estação:</b> {settings.station_name}<br/>"
                    f"<b>Emitido em:</b> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
                    ParagraphStyle("HRight", parent=subtitle_style, alignment=2),
                ),
            ],
            [Paragraph(APP_SUBTITLE, subtitle_style), ""],
        ],
        colWidths=[avail_w * 0.65, avail_w * 0.35],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#003B6F")),
                ("SPAN", (0, 1), (1, 1)),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    elements.append(header_tbl)
    elements.append(Spacer(1, 8))

    # Resumo da inspeção
    status = inspection.get("overall_status", STATUS_INDETERMINATE)
    defect_types = ", ".join(inspection.get("defect_types", [])) or "Nenhum"
    detections = inspection.get("detections", [])

    summary_data = [
        ["Identificação da Inspeção", insp_id, "Resultado Final", status],
        ["Data e Horário", inspection.get("timestamp", "-"), "Quantidade de Defeitos", str(inspection.get("defect_count", 0))],
        ["Origem da Captura", inspection.get("source", "-"), "Tempo de Processamento", f"{inspection.get('processing_time_ms', 0.0):.1f} ms"],
        ["Versão do Modelo IA", inspection.get("model_version", "-"), "Tipos de Defeitos", defect_types],
    ]
    summary_tbl = Table(
        summary_data,
        colWidths=[avail_w * 0.24, avail_w * 0.28, avail_w * 0.24, avail_w * 0.24],
    )
    summary_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (3, 0), (3, 0), _status_color(status)),
                ("TEXTCOLOR", (3, 0), (3, 0), colors.white),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(summary_tbl)
    elements.append(Spacer(1, 6))
    elements.append(
        Paragraph(
            f"<b>Parecer do Sistema:</b> {inspection.get('decision_reason', '-')}",
            body_style,
        )
    )

    # Imagens lado a lado
    elements.append(Paragraph("Registro Visual da Inspeção", section_style))
    img_w = avail_w * 0.48
    img_h = 62 * mm
    orig_img = _fit_rl_image(inspection.get("original_image_path", ""), img_w, img_h)
    anal_img = _fit_rl_image(inspection.get("analyzed_image_path", ""), img_w, img_h)

    img_table = Table(
        [
            [
                Paragraph("<b>Imagem Original (Captura)</b>", body_style),
                Paragraph("<b>Imagem Analisada (Marcações IA)</b>", body_style),
            ],
            [orig_img, anal_img],
        ],
        colWidths=[avail_w * 0.5, avail_w * 0.5],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(img_table)

    # Detalhes das detecções
    elements.append(Paragraph("Defeitos Localizados e Confiança", section_style))
    if detections:
        det_rows = [["#", "Classe", "Etiqueta", "Confiança", "Coordenadas (x1, y1, x2, y2)"]]
        for idx, d in enumerate(detections, start=1):
            x1, y1, x2, y2 = d.get("bbox_xyxy", [0, 0, 0, 0])
            det_rows.append(
                [
                    str(idx),
                    d.get("class_name", "-"),
                    d.get("display_label", "-"),
                    f"{float(d.get('confidence', 0.0)) * 100.0:.1f}%",
                    f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})",
                ]
            )
        det_tbl = Table(
            det_rows,
            colWidths=[avail_w * 0.07, avail_w * 0.18, avail_w * 0.28, avail_w * 0.15, avail_w * 0.32],
        )
        det_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00579D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (3, 0), (3, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(det_tbl)
    else:
        elements.append(
            Paragraph("Nenhuma região defeituosa registrada acima do limiar configurado.", body_style)
        )

    # Métricas técnicas da imagem
    q = inspection.get("quality_report") or {}
    if q:
        elements.append(Paragraph("Qualidade Técnica da Captura", section_style))
        elements.append(
            Paragraph(
                f"Resolução: {q.get('width', '-')}x{q.get('height', '-')} px | "
                f"Brilho médio: {q.get('brightness', '-')} | "
                f"Contraste: {q.get('contrast', '-')} | "
                f"Nitidez (Laplaciano): {q.get('sharpness', '-')}",
                body_style,
            )
        )

    elements.append(Spacer(1, 10))
    elements.append(
        Paragraph(
            "<i>Nota de Engenharia: A confiança da IA indica probabilidade estatística da detecção "
            "e deve ser validada continuamente com padrões de inspeção conhecidos e peças reais.</i>",
            ParagraphStyle("FooterNote", parent=body_style, fontSize=7.5, textColor=colors.HexColor("#64748B")),
        )
    )

    doc.build(elements)
    return pdf_path


def export_inspections_csv(inspections: list[dict[str, Any]]) -> bytes:
    """Exporta lista de inspeções para CSV UTF-8 com BOM (compatível com Excel)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(
        [
            "ID Inspeção",
            "Data/Hora",
            "Classificação Final",
            "Qtd Defeitos",
            "Tipos de Defeitos",
            "Confiança Máxima (%)",
            "Confiança Média (%)",
            "Tempo Processamento (ms)",
            "Versão Modelo",
            "Modo Demo",
            "Origem",
            "Parecer",
        ]
    )
    for row in inspections:
        writer.writerow(
            [
                row.get("inspection_id", ""),
                row.get("timestamp", ""),
                row.get("overall_status", ""),
                row.get("defect_count", 0),
                ", ".join(row.get("defect_types", [])),
                f"{float(row.get('max_confidence', 0.0)) * 100.0:.1f}",
                f"{float(row.get('avg_confidence', 0.0)) * 100.0:.1f}",
                f"{float(row.get('processing_time_ms', 0.0)):.2f}",
                row.get("model_version", ""),
                "Sim" if row.get("is_demo_mode") else "Não",
                row.get("source", ""),
                row.get("decision_reason", ""),
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")
