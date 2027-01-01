"""Génère les données d'exemple pour l'Atelier 5 :
- Manuels PDF avec figures/pictogrammes intégrés (Imprimante PX-200 et Routeur RX-500)
- Photos client d'exemple (dont img_px200_01.png utilisée dans l'Exemple 1)
- Registre de garantie en lecture seule (dont PX200-0042 utilisée dans l'Exemple 2)
"""

from pathlib import Path
import json
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from src.config import DATA_DIR, MANUALS_DIR, USER_PHOTOS_DIR, WARRANTIES_FILE


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_paper_jam_pictogram(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """Dessine le pictogramme 'Bourrage papier' : feuille coincée entre deux rouleaux + triangle !"""
    # Deux rouleaux gris
    draw.ellipse((cx - 58, cy - 16, cx - 26, cy + 16), fill="#555555", outline="#222222", width=3)
    draw.ellipse((cx + 26, cy - 16, cx + 58, cy + 16), fill="#555555", outline="#222222", width=3)
    # Feuille froissée au milieu
    paper_pts = [
        (cx - 28, cy - 42),
        (cx + 22, cy - 42),
        (cx + 28, cy - 5),
        (cx + 14, cy + 12),
        (cx + 24, cy + 40),
        (cx - 24, cy + 40),
        (cx - 18, cy + 8),
    ]
    draw.polygon(paper_pts, fill="#FFFFFF", outline="#1A1A1A", width=3)
    # Lignes de pliure sur la feuille
    draw.line((cx - 16, cy - 15, cx + 16, cy - 10), fill="#888888", width=2)
    draw.line((cx - 14, cy + 12, cx + 14, cy + 18), fill="#888888", width=2)
    # Triangle d'alerte orange en haut à droite
    tri = [(cx + 42, cy - 58), (cx + 16, cy - 14), (cx + 68, cy - 14)]
    draw.polygon(tri, fill="#FF8C00", outline="#8A3E00", width=3)
    font_exc = _load_font(26)
    draw.text((cx + 37, cy - 46), "!", fill="#FFFFFF", font=font_exc)


def _draw_toner_pictogram(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """Dessine le pictogramme 'Cartouche toner faible'."""
    draw.rounded_rectangle((cx - 52, cy - 22, cx + 52, cy + 22), radius=8, fill="#333333", outline="#111111", width=3)
    draw.rectangle((cx - 38, cy - 10, cx - 10, cy + 10), fill="#F59E0B")
    draw.rectangle((cx - 6, cy - 10, cx + 38, cy + 10), fill="#555555", outline="#CCCCCC", width=1)
    # Goutte barrée
    draw.polygon([(cx, cy - 52), (cx - 14, cy - 28), (cx + 14, cy - 28)], fill="#F59E0B", outline="#92400E", width=2)
    draw.line((cx - 24, cy - 52, cx + 24, cy - 20), fill="#DC2626", width=4)


def _draw_wifi_pictogram(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """Dessine le pictogramme 'Perte connexion Wi-Fi'."""
    for r in (48, 32, 16):
        draw.arc((cx - r, cy - r + 15, cx + r, cy + r + 15), start=220, end=320, fill="#2563EB", width=4)
    draw.ellipse((cx - 5, cy + 12, cx + 5, cy + 22), fill="#2563EB")
    # Petite croix rouge
    draw.line((cx + 22, cy - 28, cx + 44, cy - 6), fill="#DC2626", width=4)
    draw.line((cx + 44, cy - 28, cx + 22, cy - 6), fill="#DC2626", width=4)


def _draw_los_pictogram(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """Dessine le pictogramme 'LOS / Signal fibre perdu' pour le routeur RX-500."""
    draw.ellipse((cx - 38, cy - 38, cx + 38, cy + 38), outline="#DC2626", width=4)
    draw.ellipse((cx - 18, cy - 38, cx + 18, cy + 38), outline="#DC2626", width=3)
    draw.line((cx - 38, cy, cx + 38, cy), fill="#DC2626", width=3)
    draw.line((cx - 42, cy - 42, cx + 42, cy + 42), fill="#991B1B", width=5)


def create_manual_figures(tmp_dir: Path) -> dict[str, Path]:
    """Crée les figures haute lisibilité à intégrer dans les manuels PDF."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    font_title = _load_font(18)
    font_sub = _load_font(14)
    paths: dict[str, Path] = {}

    specs = [
        (
            "fig_px200_bourrage",
            _draw_paper_jam_pictogram,
            "#FF8C00",
            "Figure 1 — Voyant ORANGE clignotant",
            "Code E-04 : Bourrage papier (bac ou capot arrière)",
        ),
        (
            "fig_px200_toner",
            _draw_toner_pictogram,
            "#F59E0B",
            "Figure 2 — Voyant AMBRE fixe",
            "Code E-12 : Cartouche de toner faible ou mal insérée",
        ),
        (
            "fig_px200_wifi",
            _draw_wifi_pictogram,
            "#2563EB",
            "Figure 3 — Voyant BLEU clignotant",
            "Code W-01 : Perte de connexion Wi-Fi",
        ),
        (
            "fig_rx500_los",
            _draw_los_pictogram,
            "#DC2626",
            "Figure 1 — Voyant ROUGE clignotant (LOS)",
            "Code F-01 : Perte du signal optique fibre",
        ),
    ]

    for key, drawer, led_color, title, subtitle in specs:
        img = Image.new("RGB", (480, 230), "#F8FAFC")
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((6, 6, 474, 224), radius=12, outline="#CBD5E1", width=2)
        # Voyant LED à gauche
        draw.ellipse((30, 82, 74, 126), fill=led_color, outline="#334155", width=3)
        # Rayons de clignotement
        if "clignotant" in title.lower():
            for dx, dy in [(-28, 0), (28, 0), (0, -28), (0, 28), (-20, -20), (20, -20)]:
                draw.line((52 + dx, 104 + dy, 52 + int(dx * 1.45), 104 + int(dy * 1.45)), fill=led_color, width=3)
        drawer(draw, 220, 105)
        draw.text((24, 170), title, fill="#0F172A", font=font_title)
        draw.text((24, 195), subtitle, fill="#475569", font=font_sub)
        out = tmp_dir / f"{key}.png"
        img.save(out)
        paths[key] = out

    return paths


def create_user_photos() -> None:
    """Crée les photos client réalistes (ex: img_px200_01.png de l'Exemple 1)."""
    USER_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    font_model = _load_font(22)
    font_label = _load_font(15)

    # Photo 1 : img_px200_01.png (écran de l'imprimante PX-200 avec voyant orange clignotant + pictogramme bourrage papier)
    img1 = Image.new("RGB", (520, 300), "#1E293B")
    draw1 = ImageDraw.Draw(img1)
    # Boîtier imprimante
    draw1.rounded_rectangle((16, 16, 504, 284), radius=18, fill="#334155", outline="#64748B", width=3)
    draw1.text((38, 30), "PX-200 LASER SERIES", fill="#E2E8F0", font=font_model)
    # Écran LCD rétroéclairé
    draw1.rounded_rectangle((120, 74, 468, 246), radius=10, fill="#DBEAFE", outline="#0F172A", width=4)
    _draw_paper_jam_pictogram(draw1, 294, 160)
    # Voyant LED orange clignotant sur le côté gauche
    draw1.ellipse((46, 134, 92, 180), fill="#FF8C00", outline="#FEF3C7", width=3)
    for dx, dy in [(-28, 0), (28, 0), (0, -28), (0, 28), (-20, -20), (20, -20), (-20, 20), (20, 20)]:
        draw1.line((69 + dx, 157 + dy, 69 + int(dx * 1.4), 157 + int(dy * 1.4)), fill="#FDBA74", width=3)
    draw1.text((36, 198), "STATUS", fill="#CBD5E1", font=font_label)
    img1.save(USER_PHOTOS_DIR / "img_px200_01.png")

    # Photo 2 : img_rx500_01.png (routeur RX-500 avec voyant rouge LOS clignotant)
    img2 = Image.new("RGB", (520, 300), "#0F172A")
    draw2 = ImageDraw.Draw(img2)
    draw2.rounded_rectangle((16, 16, 504, 284), radius=18, fill="#1E293B", outline="#475569", width=3)
    draw2.text((38, 30), "RX-500 FIBRE ROUTER", fill="#F8FAFC", font=font_model)
    draw2.rounded_rectangle((120, 74, 468, 246), radius=10, fill="#FEE2E2", outline="#7F1D1D", width=4)
    _draw_los_pictogram(draw2, 294, 160)
    draw2.ellipse((46, 134, 92, 180), fill="#DC2626", outline="#FCA5A5", width=3)
    for dx, dy in [(-28, 0), (28, 0), (0, -28), (0, 28)]:
        draw2.line((69 + dx, 157 + dy, 69 + int(dx * 1.4), 157 + int(dy * 1.4)), fill="#F87171", width=3)
    draw2.text((48, 198), "LOS", fill="#FCA5A5", font=font_label)
    img2.save(USER_PHOTOS_DIR / "img_rx500_01.png")


def create_pdf_manuals(figures: dict[str, Path]) -> None:
    """Crée les manuels PDF avec texte structuré et figures intégrées."""
    MANUALS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Manuel 1 : Imprimante PX-200 ---
    doc1 = fitz.open()

    # Page 1
    p1 = doc1.new_page()
    p1.insert_text(
        (50, 60),
        "MANUEL TECHNIQUE — IMPRIMANTE LASER PX-200",
        fontsize=18,
        fontname="helv",
        color=(0.06, 0.15, 0.35),
    )
    p1.insert_textbox(
        fitz.Rect(50, 95, 545, 760),
        (
            "1. Présentation générale\n"
            "L'imprimante laser monochrome PX-200 est conçue pour un usage bureautique intensif.\n"
            "Elle dispose d'un panneau de commande frontal comprenant un écran LCD d'affichage des\n"
            "pictogrammes d'état et un voyant LED multicolore (STATUS) indiquant l'état de fonctionnement.\n\n"
            "2. États normaux du voyant STATUS\n"
            "- Voyant VERT fixe : imprimante prête.\n"
            "- Voyant VERT clignotant : impression ou préchauffage en cours.\n"
            "- Voyant ÉTEINT : mode veille profonde ou appareil hors tension.\n\n"
            "3. Numéro de série et garantie\n"
            "Le numéro de série (format PX200-XXXX) figure sur l'étiquette au dos de l'appareil.\n"
            "La garantie commerciale standard est de 24 mois à compter de la date d'achat."
        ),
        fontsize=11,
        fontname="helv",
    )

    # Page 2 : Figures et pictogrammes
    p2 = doc1.new_page()
    p2.insert_text(
        (50, 50),
        "4. Guide visuel des voyants d'alerte et pictogrammes (PX-200)",
        fontsize=15,
        fontname="helv",
        color=(0.06, 0.15, 0.35),
    )
    p2.insert_image(fitz.Rect(55, 75, 415, 248), filename=str(figures["fig_px200_bourrage"]))
    p2.insert_textbox(
        fitz.Rect(55, 252, 545, 310),
        (
            "Figure 1 (Code E-04) — Pictogramme d'une feuille coincée entre deux rouleaux avec un\n"
            "triangle d'alerte orange et voyant STATUS orange clignotant : indique un BOURRAGE PAPIER\n"
            "dans le bac d'alimentation ou derrière le capot arrière."
        ),
        fontsize=10,
        fontname="helv",
    )

    p2.insert_image(fitz.Rect(55, 315, 415, 488), filename=str(figures["fig_px200_toner"]))
    p2.insert_textbox(
        fitz.Rect(55, 492, 545, 545),
        (
            "Figure 2 (Code E-12) — Pictogramme de cartouche avec goutte barrée et voyant ambre fixe :\n"
            "indique une cartouche de toner presque vide ou mal verrouillée."
        ),
        fontsize=10,
        fontname="helv",
    )

    p2.insert_image(fitz.Rect(55, 555, 415, 728), filename=str(figures["fig_px200_wifi"]))
    p2.insert_textbox(
        fitz.Rect(55, 732, 545, 790),
        (
            "Figure 3 (Code W-01) — Pictogramme Wi-Fi avec croix rouge et voyant bleu clignotant :\n"
            "indique une perte de connexion au réseau sans fil."
        ),
        fontsize=10,
        fontname="helv",
    )

    # Page 3 : Procédures détaillées de dépannage
    p3 = doc1.new_page()
    p3.insert_text(
        (50, 55),
        "5. Procédures de dépannage détaillées — PX-200",
        fontsize=15,
        fontname="helv",
        color=(0.06, 0.15, 0.35),
    )
    p3.insert_textbox(
        fitz.Rect(50, 90, 545, 760),
        (
            "5.1 Résolution du bourrage papier (Code E-04 — Voyant orange clignotant, Figure 1)\n"
            "1. Éteignez l'imprimante PX-200 et débranchez le câble d'alimentation.\n"
            "2. Ouvrez le capot arrière en appuyant sur les deux loquets bleus.\n"
            "3. Retirez délicatement la feuille coincée entre les rouleaux en tirant bien droit dans le sens\n"
            "   du chemin papier afin d'éviter de la déchirer.\n"
            "4. Vérifiez également le bac papier inférieur et assurez-vous que les guides latéraux sont\n"
            "   correctement ajustés au format A4.\n"
            "5. Refermez fermement le capot arrière, rebranchez puis rallumez l'imprimante.\n"
            "   Le voyant STATUS doit redevenir vert fixe.\n\n"
            "5.2 Remplacement de la cartouche de toner (Code E-12 — Voyant ambre fixe, Figure 2)\n"
            "1. Ouvrez le capot supérieur de la PX-200.\n"
            "2. Tirez la poignée de la cartouche PX-T200 vers le haut.\n"
            "3. Secouez légèrement la nouvelle cartouche horizontalement, retirez la bande de protection,\n"
            "   puis insérez-la jusqu'au clic de verrouillage.\n\n"
            "5.3 Reconnexion Wi-Fi (Code W-01 — Voyant bleu clignotant, Figure 3)\n"
            "1. Maintenez le bouton Wi-Fi enfoncé pendant 5 secondes jusqu'au bip sonore.\n"
            "2. Appuyez sur le bouton WPS de votre routeur dans les 2 minutes qui suivent."
        ),
        fontsize=11,
        fontname="helv",
    )

    doc1.save(MANUALS_DIR / "manuel_imprimante_PX200.pdf")
    doc1.close()

    # --- Manuel 2 : Routeur Fibre RX-500 ---
    doc2 = fitz.open()
    rp1 = doc2.new_page()
    rp1.insert_text(
        (50, 55),
        "MANUEL TECHNIQUE — ROUTEUR FIBRE RX-500",
        fontsize=18,
        fontname="helv",
        color=(0.06, 0.15, 0.35),
    )
    rp1.insert_textbox(
        fitz.Rect(50, 90, 545, 250),
        (
            "1. Voyant d'alerte optique (LOS)\n"
            "Le routeur RX-500 surveille en permanence la ligne fibre optique (ONT intégré).\n"
            "En cas de coupure ou de courbure excessive de la jarretière optique, le voyant LOS\n"
            "clignote en rouge et l'écran affiche un globe barré (Figure 1, Code F-01)."
        ),
        fontsize=11,
        fontname="helv",
    )
    rp1.insert_image(fitz.Rect(55, 260, 415, 433), filename=str(figures["fig_rx500_los"]))
    rp1.insert_textbox(
        fitz.Rect(55, 445, 545, 720),
        (
            "2. Procédure de dépannage — Code F-01 (Voyant rouge LOS clignotant)\n"
            "1. Vérifiez que la jarretière fibre optique (connecteur vert SC/APC) est bien enclenchée\n"
            "   dans le port PON à l'arrière du routeur RX-500 et dans la prise murale PTO.\n"
            "2. Assurez-vous que le câble fibre n'est ni pincé ni plié à angle droit.\n"
            "3. Redémarrez le routeur en le débranchant 30 secondes.\n"
            "4. Si le voyant LOS reste rouge clignotant après 3 minutes, contactez le support SAV\n"
            "   pour vérifier la ligne optique."
        ),
        fontsize=11,
        fontname="helv",
    )
    doc2.save(MANUALS_DIR / "manuel_routeur_RX500.pdf")
    doc2.close()


def create_warranty_registry() -> None:
    """Crée le registre de garantie en lecture seule (JSON)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    registry = {
        "PX200-0042": {
            "numero_serie": "PX200-0042",
            "modele": "Imprimante Laser PX-200",
            "client": "Amine Benali",
            "date_achat": "2026-03-15",
            "duree_garantie_mois": 24,
            "date_fin_garantie": "2028-03-15",
            "couverture": "Pièces, main-d'œuvre et remplacement standard",
            "centre_sav": "Centre SAV Casablanca",
        },
        "PX200-0011": {
            "numero_serie": "PX200-0011",
            "modele": "Imprimante Laser PX-200",
            "client": "Salma El Idrissi",
            "date_achat": "2023-01-10",
            "duree_garantie_mois": 24,
            "date_fin_garantie": "2025-01-10",
            "couverture": "Pièces et main-d'œuvre",
            "centre_sav": "Centre SAV Rabat",
        },
        "PX200-0099": {
            "numero_serie": "PX200-0099",
            "modele": "Imprimante Laser PX-200",
            "client": "Youssef Tazi",
            "date_achat": "2025-11-20",
            "duree_garantie_mois": 36,
            "date_fin_garantie": "2028-11-20",
            "couverture": "Extension Premium 36 mois (échange J+1)",
            "centre_sav": "Centre SAV Casablanca",
        },
        "RX500-0108": {
            "numero_serie": "RX500-0108",
            "modele": "Routeur Fibre RX-500",
            "client": "Nadia Chraibi",
            "date_achat": "2025-09-01",
            "duree_garantie_mois": 24,
            "date_fin_garantie": "2027-09-01",
            "couverture": "Pièces et main-d'œuvre",
            "centre_sav": "Centre SAV Marrakech",
        },
    }
    WARRANTIES_FILE.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def generate_all() -> None:
    tmp_figures_dir = DATA_DIR / "_tmp_figures"
    figures = create_manual_figures(tmp_figures_dir)
    create_pdf_manuals(figures)
    create_user_photos()
    create_warranty_registry()
    # Nettoyage des figures temporaires (elles sont désormais embarquées dans les PDF)
    for f in tmp_figures_dir.glob("*"):
        f.unlink()
    tmp_figures_dir.rmdir()
    print(f"Manuels générés dans : {MANUALS_DIR}")
    print(f"Photos client générées dans : {USER_PHOTOS_DIR}")
    print(f"Registre de garantie généré : {WARRANTIES_FILE}")


if __name__ == "__main__":
    generate_all()
