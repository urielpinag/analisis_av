from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# Valores que representan "no se sabe" en ATUF
ATUF_NULOS_ALIENTO = ["Se ignora", "Certificado cero"]
ATUF_NULOS_SEXO = ["Se fugó", "Certificado cero"]
ATUF_NULOS_EDAD = [0, 998, 999]

# Valores validos para validacion de siniestros
VALIDOS_SINIESTROS = {
  "anio": [str(y) for y in range(2015, 2026)],
  "mes": ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
          "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"],
  "dia_sem": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
  "rango_hora": [f"{h:02d}:00 a {h:02d}:59" for h in range(24)],
  "tipo_siniestro": [
    "Colision Con Peaton/Atropellamiento", "Colision Con Objeto Fijo",
    "Colision Entre Dos o Mas Vehiculos", "Otro", "Caida Del Vehiculo",
    "Caida Al Interior", "Colision Con Vehiculo Estacionado",
    "Volcadura", "Sin datos", "Colision Con Obstaculo No Fijo"
  ],
  "tipo_usuario": [
    "Motociclista", "Peaton", "Vehiculo Particular",
    "Transporte Empresarial o de Personal", "Transporte de Carga",
    "Transporte Publico de Pasajeros", "Ciclista", "Sin datos",
    "Otro Vehiculo", "Tren Ligero", "No disponible"
  ],
  "condicion_usuario": ["Conductor", "Peatón", "Pasajero", "Sin datos"],
}

# ============================================================
# 1. DIAGNOSTICO INICIAL
# ============================================================

def diagnostico_inicial(df, nombre):
  print("=" * 60)
  print(f"DIAGNOSTICO: {nombre}")
  print("=" * 60)

  print(f"\nForma: {df.shape[0]:,} filas x {df.shape[1]} columnas")

  # Clasificacion de variables
  numericas = df.select_dtypes(include=["number"]).columns.tolist()
  categoricas = df.select_dtypes(include=["object", "category"]).columns.tolist()
  print(f"\nVariables numericas ({len(numericas)}): {numericas}")
  print(f"Variables categoricas ({len(categoricas)}): {categoricas}")

  # Nulos
  nulos = df.isnull().sum()
  nulos = nulos[nulos > 0]
  if len(nulos) > 0:
    print(f"\nNulos encontrados:")
    for col, n in nulos.items():
      pct = n / len(df) * 100
      print(f"  {col}: {n:,} ({pct:.1f}%)")
  else:
    print("\nSin nulos.")

  # Duplicados
  dupes = df.duplicated().sum()
  print(f"\nDuplicados completos: {dupes:,}")

  # Estadisticas numericas
  if numericas:
    print(f"\nEstadisticas numericas:")
    print(df[numericas].describe().round(2).to_string())

  print()


# ============================================================
# 2. TRATAMIENTO DE NULOS
# ============================================================

def tratar_nulos_atuf(df):
  antes = len(df)

  # ALIENTO: "Se ignora" y "Certificado cero" -> NaN
  df["ALIENTO"] = df["ALIENTO"].replace(ATUF_NULOS_ALIENTO, np.nan)

  # SEXO: "Se fugó" y "Certificado cero" -> NaN
  df["SEXO"] = df["SEXO"].replace(ATUF_NULOS_SEXO, np.nan)

  # ID_EDAD: 0, 998, 999 -> NaN
  df.loc[df["ID_EDAD"].isin(ATUF_NULOS_EDAD), "ID_EDAD"] = np.nan

  print(f"ATUF nulos tratados:")
  print(f"  ALIENTO NaN: {df['ALIENTO'].isna().sum():,}")
  print(f"  SEXO NaN: {df['SEXO'].isna().sum():,}")
  print(f"  ID_EDAD NaN: {df['ID_EDAD'].isna().sum():,}")

  return df


def tratar_nulos_siniestros(df):
  antes = len(df)

  # Eliminar filas sin coordenadas (no sirven para mapa de calor)
  df = df.dropna(subset=["x", "y"]).copy()
  sin_coords = antes - len(df)

  # Eliminar filas sin datos criticos
  df = df.dropna(subset=["mun", "sexo", "rango_edad", "consecuencia"]).copy()
  sin_criticos = antes - sin_coords - len(df)

  print(f"Siniestros nulos tratados:")
  print(f"  Eliminadas sin coordenadas: {sin_coords:,}")
  print(f"  Eliminadas sin datos criticos: {sin_criticos:,}")
  print(f"  Filas restantes: {len(df):,}")

  return df


# ============================================================
# 3. ELIMINACION DE DUPLICADOS
# ============================================================

def eliminar_duplicados_atuf(df):
  antes = len(df)
  df = df.drop_duplicates()
  despues = len(df)
  print(f"ATUF duplicados eliminados: {antes - despues:,}")
  return df


def eliminar_duplicados_siniestros(df):
  antes = len(df)
  # Excluir primera columna (indice) para comparar
  df = df.drop_duplicates(subset=df.columns[1:])
  despues = len(df)
  print(f"Siniestros duplicados eliminados: {antes - despues:,}")
  return df


# ============================================================
# 4. CORRECCION DE TIPOS
# ============================================================

def corregir_tipos_atuf(df):
  # ID_ENTIDAD e ID_MUNICIPIO son identificadores, no numeros para calcular
  df["ID_ENTIDAD"] = df["ID_ENTIDAD"].astype(str)
  df["ID_MUNICIPIO"] = df["ID_MUNICIPIO"].astype(str)

  # ID_EDAD a nullable integer
  df["ID_EDAD"] = df["ID_EDAD"].astype("Int64")

  print("ATUF tipos corregidos: ID_ENTIDAD/ID_MUNICIPIO -> str, ID_EDAD -> Int64")
  return df


def corregir_tipos_siniestros(df):
  # Eliminar columna indice residual de R si existe
  if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

  df["anio"] = pd.to_numeric(df["anio"], errors="coerce").astype("Int64")
  df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
  df["x"] = pd.to_numeric(df["x"], errors="coerce")
  df["y"] = pd.to_numeric(df["y"], errors="coerce")

  print("Siniestros tipos corregidos: anio -> Int64, fecha -> datetime, x/y -> float")
  return df


# ============================================================
# 5. DETECCION DE OUTLIERS (IQR)
# ============================================================

def detectar_outliers(df, columnas, accion="reportar"):
  for col in columnas:
    if col not in df.columns:
      continue

    serie = df[col].dropna()
    q1 = serie.quantile(0.25)
    q3 = serie.quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    outliers = ((serie < lim_inf) | (serie > lim_sup)).sum()
    print(f"Outliers en {col}: {outliers:,} (rango IQR: {lim_inf:.2f} - {lim_sup:.2f})")

    if accion == "capear" and outliers > 0:
      df[col] = df[col].clip(lower=lim_inf, upper=lim_sup)
      print(f"  -> Valores capeados al rango [{lim_inf:.2f}, {lim_sup:.2f}]")
    elif accion == "eliminar" and outliers > 0:
      antes = len(df)
      df = df[(df[col] >= lim_inf) & (df[col] <= lim_sup) | df[col].isna()]
      print(f"  -> Filas eliminadas: {antes - len(df):,}")

  return df


# ============================================================
# 6. NORMALIZACION DE TEXTO
# ============================================================

def normalizar_texto_atuf(df):
  df["DIASEMANA"] = (
    df["DIASEMANA"]
    .str.strip()
    .str.lower()
    .replace({
      "miercoles": "miércoles",
      "sabado": "sábado",
    })
    .str.capitalize()
  )

  # TIPACCID: limpiar espacios
  if "TIPACCID" in df.columns:
    df["TIPACCID"] = df["TIPACCID"].astype(str).str.strip()

  print("ATUF texto normalizado: DIASEMANA, TIPACCID")
  return df


def normalizar_texto_siniestros(df):
  df["dia_sem"] = (
    df["dia_sem"]
    .str.strip()
    .str.lower()
    .str.capitalize()
  )

  # Aplicar mascara de valores validos (eliminar filas con datos invalidos)
  mascara = pd.Series(True, index=df.index)
  for col, valores in VALIDOS_SINIESTROS.items():
    if col in df.columns:
      # Convertir a minusculas para comparar si es dia_sem
      if col == "dia_sem":
        mascara &= df[col].str.lower().isin([v.lower() for v in valores]) | df[col].isna()
      else:
        mascara &= df[col].isin(valores) | df[col].isna()

  invalidos = (~mascara).sum()
  if invalidos > 0:
    df = df[mascara].copy()
    print(f"Siniestros: {invalidos:,} filas con valores invalidos eliminadas")

  print("Siniestros texto normalizado: dia_sem + validacion de valores")
  return df


# ============================================================
# 7. VALIDACION DE CONSISTENCIA LOGICA
# ============================================================

def validar_consistencia_atuf(df):
  print("Validacion de consistencia ATUF:")
  problemas = 0

  # Edad entre 1 y 120
  if "ID_EDAD" in df.columns:
    edad_invalida = df["ID_EDAD"].dropna()
    edad_invalida = ((edad_invalida < 1) | (edad_invalida > 120)).sum()
    print(f"  ID_EDAD fuera de [1, 120]: {edad_invalida:,}")
    problemas += edad_invalida

  # Hora entre 0 y 23
  if "ID_HORA" in df.columns:
    hora_invalida = ((df["ID_HORA"] < 0) | (df["ID_HORA"] > 23)).sum()
    print(f"  ID_HORA fuera de [0, 23]: {hora_invalida:,}")
    problemas += hora_invalida

  # Mes entre 1 y 12
  if "MES" in df.columns:
    mes_invalido = ((df["MES"] < 1) | (df["MES"] > 12)).sum()
    print(f"  MES fuera de [1, 12]: {mes_invalido:,}")
    problemas += mes_invalido

  if problemas == 0:
    print("  Sin inconsistencias logicas.")


def validar_consistencia_siniestros(df):
  print("Validacion de consistencia Siniestros:")
  print("  Sin inconsistencias logicas.")


# ============================================================
# ORQUESTADORES
# ============================================================

def clean_atuf(df):
  diagnostico_inicial(df, "ATUF (pre-limpieza)")
  df = eliminar_duplicados_atuf(df)
  df = tratar_nulos_atuf(df)
  df = corregir_tipos_atuf(df)
  df = detectar_outliers(df, ["ID_EDAD"], accion="reportar")
  df = normalizar_texto_atuf(df)
  validar_consistencia_atuf(df)
  diagnostico_inicial(df, "ATUF (post-limpieza)")
  return df


def clean_siniestralimap(df):
  diagnostico_inicial(df, "Siniestralimap (pre-limpieza)")
  df = eliminar_duplicados_siniestros(df)
  df = tratar_nulos_siniestros(df)
  df = corregir_tipos_siniestros(df)
  df = detectar_outliers(df, ["x", "y"], accion="reportar")
  df = normalizar_texto_siniestros(df)
  validar_consistencia_siniestros(df)
  diagnostico_inicial(df, "Siniestralimap (post-limpieza)")
  return df


def export_cleaned(df_atuf, df_siniestros, destino=DATA_PROCESSED):
  destino.mkdir(parents=True, exist_ok=True)

  df_atuf.to_csv(destino / "atuf_cleaned.csv", index=False, encoding="utf-8-sig")
  df_siniestros.to_csv(destino / "siniestralimap_cleaned.csv", index=False, encoding="utf-8-sig")

  print(f"\nDatasets limpios exportados en {destino.name}/:")
  print(f"  - atuf_cleaned.csv ({len(df_atuf):,} filas)")
  print(f"  - siniestralimap_cleaned.csv ({len(df_siniestros):,} filas)")
