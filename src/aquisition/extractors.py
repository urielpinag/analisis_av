from huggingface_hub import snapshot_download
import pandas as pd
import numpy as np
import glob


def download_dataset():
  repo_id = "angpi/dataset_analisis_av"
  ruta_local = "../data/raw"
  snapshot_download(
      repo_id=repo_id,
      repo_type="dataset",
      local_dir=ruta_local,
      local_dir_use_symlinks=False  
  )
  print(f"Dataset descargado correctamente en: {ruta_local}")

def load_datasets():
  # ATUF dataset (encoding utf-8-sig para manejar BOM en columna COBERTURA)
  atuf_dataset = glob.glob("../data/raw/atuf/*.csv")
  df_atuf = pd.concat(
      (pd.read_csv(f, encoding="utf-8-sig", low_memory=False) for f in sorted(atuf_dataset)),
      ignore_index=True
  )
  # Siniestralimap dataset (encoding latin-1, NA como nulos)
  df_siniestralimap = pd.read_csv(
      "../data/raw/siniestralimap/siniestralimap-2026-04-14.csv",
      encoding="latin-1",
      low_memory=False,
      na_values=["NA", ""]
  )
  # Liga MX dataset (encoding utf-8-sig para manejar BOM en columna Country)
  df_ligamx = pd.read_csv(
      "../data/raw/ligamx/MEX.csv",
      encoding="utf-8-sig"
  )

  return df_atuf, df_siniestralimap, df_ligamx

def dataset_creation(df_atuf, df_siniestralimap, df_ligamx):
  ruta_interim = "../data/interim"
  df_siniestralimap.to_csv(f"{ruta_interim}/siniestralimap_clean.csv", index=False)
  df_atuf.to_csv(f"{ruta_interim}/atuf_clean.csv", index=False)
  df_ligamx.to_csv(f"{ruta_interim}/ligamx_clean.csv", index=False)

  print("Datasets exportados en data/interim/:")
  print(f"  - siniestralimap_clean.csv ({len(df_siniestralimap):,} filas)")
  print(f"  - atuf_clean.csv ({len(df_atuf):,} filas)")
  print(f"  - ligamx_clean.csv ({len(df_ligamx):,} filas)")
  
def data_extractor():
  download_dataset()
  df_atuf, df_siniestralimap, df_ligamx = load_datasets()
  dataset_creation(df_atuf, df_siniestralimap, df_ligamx)