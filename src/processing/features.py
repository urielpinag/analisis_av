from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

COLS_MUERTOS = ["CONDMUERTO", "PASAMUERTO", "PEATMUERTO", "CICLMUERTO", "OTROMUERTO", "NEMUERTO"]
COLS_HERIDOS = ["CONDHERIDO", "PASAHERIDO", "PEATHERIDO", "CICLHERIDO", "OTROHERIDO", "NEHERIDO"]


def crear_fecha_atuf(df):
  return pd.to_datetime(
    {"year": df["ANIO"], "month": df["MES"], "day": df["ID_DIA"]},
    errors="coerce",
  )


def crear_totales_victimas(df):
  df["total_muertos"] = df[COLS_MUERTOS].sum(axis=1)
  df["total_heridos"] = df[COLS_HERIDOS].sum(axis=1)
  return df


def crear_gravedad(df):
  df["gravedad"] = np.where(
    df["total_muertos"] > 0, "Fatal",
    np.where(df["total_heridos"] > 0, "Con heridos", "Solo daños")
  )
  return df


def build_atuf_master(df):
  print(f"Construyendo ATUF Master: {len(df):,} filas")

  df["fecha"] = crear_fecha_atuf(df)
  invalidas = df["fecha"].isna().sum()
  print(f"  Fechas invalidas: {invalidas:,}")

  df = crear_totales_victimas(df)
  df = crear_gravedad(df)
  print(f"  Gravedad: {df['gravedad'].value_counts().to_dict()}")

  return df


def export_atuf_master(df, destino=DATA_PROCESSED):
  destino.mkdir(parents=True, exist_ok=True)
  ruta = destino / "atuf_master.csv"
  df.to_csv(ruta, index=False, encoding="utf-8-sig")
  print(f"Exportado: {ruta.name} ({len(df):,} filas x {len(df.columns)} cols)")
