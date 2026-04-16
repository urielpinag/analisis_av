import pandas as pd
import numpy as np

RUTA_SINIESTROS = "../../data/raw/siniestralimap"
RUTA_INTERIM = "../../data/interim"
RUTA_PROCESSED = "../../data/processed"
RUTA_LIGAMX = "../../data/interim/ligamx_clean.csv"

df_atus = pd.read_csv(
    f"{RUTA_INTERIM}/full_atus_columns.csv",
    encoding="utf-8-sig",
    low_memory=False
)

df_siniestralimap = pd.read_csv(
    f"{RUTA_INTERIM}/full_siniestros_columns.csv",
    encoding="utf-8-sig",
    low_memory=False,
    na_values=["NA", ""]
)

#Primero hacwemos el manejo de los duplicados
df_atus = df_atus.drop_duplicates()
df_siniestralimap = df_siniestralimap.drop_duplicates(subset=df_siniestralimap.columns[1:])


#Creacion de datasetnuevos
df_atus.to_csv(f"{RUTA_INTERIM}/full_atus_nodups.csv", header=True, index=False, encoding="utf-8-sig")
df_siniestralimap.to_csv(f"{RUTA_INTERIM}/full_siniestros_nodups.csv", header= True, index=False, encoding="utf-8-sig")


#Manejo de nulos, en este caso atuf no tiene nulos entonces solamente manejaremos los nulos de siniestros
#En este caso haremos drop a los datos que tienen nulos en la columna x y y debido a que no podemos suponer informacion ya que son coordenadas
#Entonces obtamos por eliminarlas


df_siniestralimap = pd.read_csv(
    f"{RUTA_INTERIM}/full_siniestros_nodups.csv",
    encoding="utf-8-sig",
    low_memory=False,
    na_values=["NA", ""]
)

df_siniestralimap = df_siniestralimap.dropna(subset=["x", "y", "calle_1", "sexo", "rango_edad", "consecuencia", "mun"])

df_siniestralimap.to_csv(f"{RUTA_INTERIM}/full_siniestros_nonulls.csv", header= True, index=False, encoding="utf-8-sig")

#Manejo de errores de datos como una entrada mal
# Valores válidos por columna
#Aqui paso lo mismo que en los nulos los tipos de datos del atus estan correctos los de sinistros no

df_siniestralimap = pd.read_csv(
    f"{RUTA_INTERIM}/full_siniestros_nonulls.csv",
    encoding="utf-8-sig",
    low_memory=False,
    na_values=["NA", ""]
)

validos = {
    "anio": [str(y) for y in range(2015, 2026)],
    "mes": ["Enero","Febrero","Marzo","Abril","Mayo","Junio",
            "Julio","Agosto","Septiembre","Octubre","Noviembre","Diciembre"],
    "dia_sem": ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"],
    "rango_hora": [f"{h:02d}:00 a {h:02d}:59" for h in range(24)],
    "tipo_siniestro": ["Colision Con Peaton/Atropellamiento","Colision Con Objeto Fijo",
                       "Colision Entre Dos o Mas Vehiculos","Otro","Caida Del Vehiculo",
                       "Caida Al Interior","Colision Con Vehiculo Estacionado",
                       "Volcadura","Sin datos","Colision Con Obstaculo No Fijo"],
    "tipo_usuario": ["Motociclista","Peaton","Vehiculo Particular",
                     "Transporte Empresarial o de Personal","Transporte de Carga",
                     "Transporte Publico de Pasajeros","Ciclista","Sin datos",
                     "Otro Vehiculo","Tren Ligero","No disponible"],
    "condicion_usuario": ["Conductor","Peatón","Pasajero","Sin datos"]
}

for col, valores in validos.items():
    invalidos = df_siniestralimap[~df_siniestralimap[col].isin(valores) & df_siniestralimap[col].notna()]

mascara = pd.Series(True, index=df_siniestralimap.index)
for col, valores in validos.items():
    mascara &= df_siniestralimap[col].isin(valores) | df_siniestralimap[col].isna()


df_siniestralimap.to_csv(f"{RUTA_INTERIM}/full_siniestros_noerrors.csv", header= True, index=False, encoding="utf-8-sig")

#Manejo de tipos de datos y eliminacion de columnas de mas
#Aqui paso lo mismo que en los nulos los tipos de datos del atus estan correctos los de sinistros no

df_siniestralimap = pd.read_csv(
    f"{RUTA_INTERIM}/full_siniestros_noerrors.csv",
    encoding="utf-8-sig",
    low_memory=False,
    na_values=["NA", ""]
)

#Eliminar columna indice residual de R
if "Unnamed: 0" in df_siniestralimap.columns:
    df_siniestralimap.drop(columns=["Unnamed: 0"], inplace=True)

#Manejo de tipos de datos
df_siniestralimap["anio"] = df_siniestralimap["anio"].astype(int)
df_siniestralimap["fecha"] = pd.to_datetime(df_siniestralimap["fecha"], errors="coerce")
df_siniestralimap["x"] = pd.to_numeric(df_siniestralimap["x"], errors="coerce")
df_siniestralimap["y"] = pd.to_numeric(df_siniestralimap["y"], errors="coerce")

df_siniestralimap.to_csv(f"{RUTA_INTERIM}/full_siniestros_righttypes.csv", header= True, index=False, encoding="utf-8-sig")

#Normalizacion de datos categoricos

df_atus = pd.read_csv(
    f"{RUTA_INTERIM}/full_atus_nodups.csv",
    encoding="utf-8-sig",
    low_memory=False
)

df_siniestralimap = pd.read_csv(
    f"{RUTA_INTERIM}/full_siniestros_righttypes.csv",
    encoding="utf-8-sig",
    low_memory=False,
    na_values=["NA", ""]
)

df_atus['DIASEMANA'] = (
    df_atus['DIASEMANA']
    .str.strip()
    .str.lower()
    .replace({
        'miercoles': 'miércoles',
        'sabado': 'sábado'
    })
    .str.capitalize()
)

df_siniestralimap['dia_sem'] = (
    df_siniestralimap['dia_sem']
    .str.strip()
    .str.lower()
    .str.capitalize()
)

df_siniestralimap = df_siniestralimap.drop_duplicates(subset=df_siniestralimap.columns[1:])

df_atus.to_csv(f"{RUTA_INTERIM}/full_atus_norm.csv", header= True, index=False, encoding="utf-8-sig")
df_siniestralimap.to_csv(f"{RUTA_INTERIM}/full_siniestros_norm.csv", header= True, index=False, encoding="utf-8-sig")

print("La limpieza a termina y esta completa!!!!!!!!!")