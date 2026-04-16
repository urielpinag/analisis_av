from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

COLS_DROP_ATUF = ["ESTATUS", "ID_MINUTO", "COBERTURA", "CINTURON", "CAPAROD"]
COLS_DROP_SINIESTROS = ["dia", "consecutivo", "Unnamed: 0"]
ID_JALISCO = 14


def preclean_atuf(df):
  df = df.drop(columns=COLS_DROP_ATUF, errors="ignore")
  df = df[df["ID_ENTIDAD"] == ID_JALISCO].copy()
  print(f"ATUF pre-limpio: {len(df):,} filas (solo Jalisco)")
  return df


def preclean_siniestralimap(df):
  df = df.drop(columns=COLS_DROP_SINIESTROS, errors="ignore")
  print(f"Siniestralimap pre-limpio: {len(df):,} filas")
  return df


def export_precleaned(df_atuf, df_siniestralimap, destino=DATA_INTERIM):
  destino.mkdir(parents=True, exist_ok=True)

  df_atuf.to_csv(destino / "atuf_precleaned.csv", index=False, encoding="utf-8-sig")
  df_siniestralimap.to_csv(destino / "siniestralimap_precleaned.csv", index=False, encoding="utf-8-sig")

  print("Datasets pre-limpios exportados en data/interim/:")
  print(f"  - atuf_precleaned.csv ({len(df_atuf):,} filas)")
  print(f"  - siniestralimap_precleaned.csv ({len(df_siniestralimap):,} filas)")
