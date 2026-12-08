"""Configuración de pytest: permite importar los módulos de app/ (riesgo, gfs_vivo, modelo...)."""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
