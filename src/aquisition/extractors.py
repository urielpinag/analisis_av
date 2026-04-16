from pathlib import Path
from huggingface_hub import snapshot_download
import pandas as pd
import glob

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

REPO_ID = "angpi/dataset_analisis_av"


def download_dataset(destino=DATA_RAW):
  snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=str(destino),
    local_dir_use_symlinks=False
  )
  print(f"Dataset descargado correctamente en: {destino}")


def create_dataframes():
  archivos_atuf = sorted(glob.glob(str(DATA_RAW / "atuf" / "*.csv")))
  if not archivos_atuf:
    raise FileNotFoundError(f"No se encontraron CSVs en {DATA_RAW / 'atuf'}")

  df_atuf = pd.concat(
    (pd.read_csv(f, encoding="utf-8-sig", low_memory=False) for f in archivos_atuf),
    ignore_index=True
  )

  df_siniestralimap = pd.read_csv(
    DATA_RAW / "siniestralimap" / "siniestralimap-2026-04-14.csv",
    encoding="latin-1",
    low_memory=False,
    na_values=["NA", ""]
  )

  print(f"ATUF: {len(df_atuf):,} filas desde {len(archivos_atuf)} archivos")
  print(f"Siniestralimap: {len(df_siniestralimap):,} filas")

  return df_atuf, df_siniestralimap


def export_datasets(df_atuf, df_siniestralimap, destino=DATA_INTERIM):
  destino.mkdir(parents=True, exist_ok=True)

  df_atuf.to_csv(destino / "atuf_clean.csv", index=False)
  df_siniestralimap.to_csv(destino / "siniestralimap_clean.csv", index=False)

  print("Datasets exportados en data/interim/:")
  print(f"  - atuf_clean.csv ({len(df_atuf):,} filas)")
  print(f"  - siniestralimap_clean.csv ({len(df_siniestralimap):,} filas)")
