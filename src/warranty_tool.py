"""Outil local `consulter_garantie` en lecture seule pour l'agent vérificateur de garantie."""

from datetime import date
import json
from langchain_core.tools import tool

from src.config import WARRANTIES_FILE


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Interroge le registre de garantie en lecture seule à partir d'un numéro de série.

    Args:
        numero_serie: Le numéro de série de l'appareil (ex: 'PX200-0042').

    Returns:
        Une chaîne JSON contenant l'état de garantie et les détails de l'appareil.
    """
    if not WARRANTIES_FILE.exists():
        return json.dumps(
            {"trouve": False, "erreur": "Registre de garantie introuvable."},
            ensure_ascii=False,
        )

    with WARRANTIES_FILE.open("r", encoding="utf-8") as f:
        registry: dict = json.load(f)

    cle = numero_serie.strip().upper()
    record = registry.get(cle)
    if not record:
        return json.dumps(
            {
                "trouve": False,
                "numero_serie": cle,
                "message": f"Aucun appareil enregistré sous le numéro de série '{cle}'.",
            },
            ensure_ascii=False,
        )

    fin_garantie = date.fromisoformat(record["date_fin_garantie"])
    aujourdhui = date.today()
    sous_garantie = aujourdhui <= fin_garantie
    jours_restants = (fin_garantie - aujourdhui).days if sous_garantie else 0

    result = {
        "trouve": True,
        **record,
        "date_verification": aujourdhui.isoformat(),
        "sous_garantie": sous_garantie,
        "statut": "Sous garantie" if sous_garantie else "Garantie expirée",
        "jours_restants": jours_restants,
    }
    return json.dumps(result, ensure_ascii=False)
