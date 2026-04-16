import pandas as pd
import numpy as np

RUTA_SINIESTROS = "../../data/raw/siniestralimap"
RUTA_INTERIM = "../../data/interim"
RUTA_PROCESSED = "../../data/processed"
RUTA_LIGAMX = "../../data/interim/ligamx_clean.csv"

df_atus = pd.read_csv(
    f"{RUTA_INTERIM}/full_atus.csv",
    encoding="utf-8-sig",
    low_memory=False
)

df_siniestralimap = pd.read_csv(
    f"{RUTA_SINIESTROS}/siniestralimap-2026-04-14.csv",
    encoding="latin-1",
    low_memory=False,
    na_values=["NA", ""]
)


#En este caso debido a que tenemos un diccionario de datos vamos a quitar columnas que no sean utiles a nuestro analisis
df_atus.drop(columns=['ESTATUS', 'ID_DIA', 'ID_MINUTO', 'COBERTURA', 'CINTURON', 'CAPAROD' ], errors='ignore', inplace=True)
#Por ultimo para atus seleccionamos solamente las entidades de jalisco
df_atus = df_atus[df_atus['ID_ENTIDAD'] == 14]

#En este caso dimes una vista rapida de las columnas y eliminamos las que no nos sirve
df_siniestralimap.drop(columns=['dia', '', 'consecutivo'], errors='ignore', inplace=True)


#Creacion de datasetnuevos
df_atus.to_csv(r"..\..\data\interim\full_atus_columns.csv", header=True, index=False, encoding="utf-8-sig")
df_siniestralimap.to_csv(r"..\..\data\interim\full_siniestros_columns.csv", header= True, index=False, encoding="utf-8-sig")




