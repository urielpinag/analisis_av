from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


def cargar_datos():
  plt.ion()  # Modo interactivo: las gráficas no bloquean la ejecución
  df = pd.read_csv(DATA_PROCESSED / "atuf_master.csv", low_memory=False)
  df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
  return df


def preparar_variables(df):
  df_alc = df[df["ALIENTO"].isin(["Sí", "No"])].copy()

  bins = [0, 17, 27, 37, 47, 59, 120]
  labels = ["0-17", "18-27", "28-37", "38-47", "48-59", "60+"]
  df["rango_edad"] = pd.cut(df["ID_EDAD"], bins=bins, labels=labels, right=True)
  df_alc["rango_edad"] = pd.cut(df_alc["ID_EDAD"], bins=bins, labels=labels, right=True)

  def vehiculo_principal(row):
    if row["MOTOCICLET"] > 0 and row["AUTOMOVIL"] == 0:
      return "Motocicleta"
    elif row["BICICLETA"] > 0 and row["AUTOMOVIL"] == 0 and row["MOTOCICLET"] == 0:
      return "Bicicleta"
    elif row["AUTOMOVIL"] > 0:
      return "Automóvil"
    else:
      return "Otro"

  df["vehiculo"] = df.apply(vehiculo_principal, axis=1)
  df_alc["vehiculo"] = df_alc.apply(vehiculo_principal, axis=1)

  df_sexo = df[df["SEXO"].isin(["Hombre", "Mujer"])].copy()

  dias_order = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
  df["dia_norm"] = df["DIASEMANA"].str.strip().str.capitalize()
  df_alc["dia_norm"] = df_alc["DIASEMANA"].str.strip().str.capitalize()

  df["fuga_proxy"] = df["SEXO"].isna().astype(int)

  return df, df_alc, df_sexo, dias_order


# ============================================================
# PREGUNTA 1: Género y Causa
# ============================================================

def p1_genero_causa(df_sexo, df_alc):
  # Tipo de accidente por sexo
  top_tipos = df_sexo["TIPACCID"].value_counts().head(6).index
  df_sexo_top = df_sexo[df_sexo["TIPACCID"].isin(top_tipos)]

  fig, axes = plt.subplots(1, 2, figsize=(16, 6))
  ct = pd.crosstab(df_sexo_top["TIPACCID"], df_sexo_top["SEXO"])
  ct = ct.loc[top_tipos]
  ct.plot(kind="barh", ax=axes[0], color=["#66c2a5", "#fc8d62"])
  axes[0].set_title("Tipo de accidente por sexo", fontsize=13)
  axes[0].set_xlabel("Cantidad")
  axes[0].set_ylabel("")
  axes[0].legend(title="Sexo")

  ct_norm = ct.div(ct.sum(axis=1), axis=0) * 100
  ct_norm.plot(kind="barh", stacked=True, ax=axes[1], color=["#66c2a5", "#fc8d62"])
  axes[1].set_title("Proporción de sexo por tipo (%)", fontsize=13)
  axes[1].set_xlabel("Porcentaje")
  axes[1].set_ylabel("")
  axes[1].axvline(x=50, color="gray", linestyle="--", alpha=0.5)
  plt.tight_layout()
  plt.show()

  # Donut alcohol por sexo
  df_alc_sexo = df_alc[df_alc["SEXO"].isin(["Hombre", "Mujer"])]
  fig, axes = plt.subplots(1, 2, figsize=(12, 5))
  for i, sexo in enumerate(["Hombre", "Mujer"]):
    sub = df_alc_sexo[df_alc_sexo["SEXO"] == sexo]["ALIENTO"].value_counts()
    colors = ["#2ecc71", "#e74c3c"] if sub.index[0] == "No" else ["#e74c3c", "#2ecc71"]
    wedges, texts, autotexts = axes[i].pie(
      sub, labels=sub.index, autopct="%1.1f%%", colors=colors,
      startangle=90, pctdistance=0.75, textprops={"fontsize": 11}
    )
    centre = plt.Circle((0, 0), 0.50, fc="white")
    axes[i].add_artist(centre)
    axes[i].set_title(f"{sexo}", fontsize=13)
  fig.suptitle("Proporción de alcohol por sexo", fontsize=14, y=1.02)
  plt.tight_layout()
  plt.show()

  # Tasas proporcionales por sexo
  stats_sexo = df_sexo.groupby("SEXO").agg(
    accidentes=("total_muertos", "size"),
    muertos=("total_muertos", "sum"),
    heridos=("total_heridos", "sum"),
  ).reset_index()
  stats_sexo["tasa_fatal_1k"] = (stats_sexo["muertos"] / stats_sexo["accidentes"] * 1000).round(2)
  stats_sexo["tasa_heridos_1k"] = (stats_sexo["heridos"] / stats_sexo["accidentes"] * 1000).round(2)

  fig, axes = plt.subplots(1, 2, figsize=(14, 5))
  axes[0].bar(stats_sexo["SEXO"], stats_sexo["tasa_fatal_1k"], color=["#66c2a5", "#fc8d62"], edgecolor="white")
  axes[0].set_title("Tasa de fatalidad por 1,000 acc (por sexo)", fontsize=13)
  axes[0].set_ylabel("Muertos / 1,000 acc")
  for i, v in enumerate(stats_sexo["tasa_fatal_1k"]):
    axes[0].annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=11)
  axes[1].bar(stats_sexo["SEXO"], stats_sexo["tasa_heridos_1k"], color=["#66c2a5", "#fc8d62"], edgecolor="white")
  axes[1].set_title("Tasa de heridos por 1,000 acc (por sexo)", fontsize=13)
  axes[1].set_ylabel("Heridos / 1,000 acc")
  for i, v in enumerate(stats_sexo["tasa_heridos_1k"]):
    axes[1].annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=11)
  plt.tight_layout()
  plt.show()

  # Respuesta
  print("RESPUESTA P1:")
  print(f"  Accidentes Hombres: {stats_sexo[stats_sexo['SEXO']=='Hombre']['accidentes'].values[0]:,}")
  print(f"  Accidentes Mujeres: {stats_sexo[stats_sexo['SEXO']=='Mujer']['accidentes'].values[0]:,}")
  print(f"  Causa más común Hombres: {df_sexo[df_sexo['SEXO']=='Hombre']['TIPACCID'].value_counts().index[0]}")
  print(f"  Causa más común Mujeres: {df_sexo[df_sexo['SEXO']=='Mujer']['TIPACCID'].value_counts().index[0]}")


# ============================================================
# PREGUNTA 2: Edad y Fatalidad
# ============================================================

def p2_edad_fatalidad(df, df_alc):
  df_edad = df.dropna(subset=["rango_edad"]).copy()
  muertos_edad = df_edad.groupby("rango_edad", observed=False)["total_muertos"].sum()
  accidentes_edad = df_edad.groupby("rango_edad", observed=False).size()
  tasa_fatal = (muertos_edad / accidentes_edad * 1000).round(2)

  fig, axes = plt.subplots(1, 3, figsize=(18, 5))
  muertos_edad.plot(kind="bar", ax=axes[0], color="#e74c3c", edgecolor="white")
  axes[0].set_title("Total de muertos por rango de edad", fontsize=13)
  axes[0].set_ylabel("Muertos")
  axes[0].tick_params(axis="x", rotation=0)

  tasa_fatal.plot(kind="bar", ax=axes[1], color="#e67e22", edgecolor="white")
  axes[1].set_title("Tasa de fatalidad por 1,000 acc", fontsize=13)
  axes[1].set_ylabel("Muertos / 1,000 acc")
  axes[1].tick_params(axis="x", rotation=0)

  grav_edad = pd.crosstab(df_edad["rango_edad"], df_edad["gravedad"], normalize="index") * 100
  cols_g = [c for c in ["Fatal", "Con heridos", "Solo daños"] if c in grav_edad.columns]
  grav_edad[cols_g].plot(kind="bar", stacked=True, ax=axes[2],
    color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
  axes[2].set_title("Gravedad por rango de edad (%)", fontsize=13)
  axes[2].set_ylabel("Porcentaje")
  axes[2].tick_params(axis="x", rotation=0)
  axes[2].legend(title="Gravedad", bbox_to_anchor=(1.05, 1))
  plt.tight_layout()
  plt.show()

  # Boxplot edad con/sin alcohol
  df_alc_box = df_alc.dropna(subset=["ID_EDAD"]).copy()
  fig, ax = plt.subplots(figsize=(10, 5))
  data_no = df_alc_box[df_alc_box["ALIENTO"] == "No"]["ID_EDAD"].dropna()
  data_si = df_alc_box[df_alc_box["ALIENTO"] == "Sí"]["ID_EDAD"].dropna()
  bp = ax.boxplot([data_no, data_si], labels=["No", "Sí"], patch_artist=True,
    widths=0.4, medianprops={"color": "black", "linewidth": 2})
  bp["boxes"][0].set_facecolor("#2ecc71")
  bp["boxes"][1].set_facecolor("#e74c3c")
  ax.set_title("Distribución de edad: con vs sin alcohol", fontsize=14)
  ax.set_xlabel("Aliento alcohólico")
  ax.set_ylabel("Edad")
  plt.tight_layout()
  plt.show()

  # Respuesta
  rango_max_muertos = muertos_edad.idxmax()
  rango_max_tasa = tasa_fatal.idxmax()
  print("RESPUESTA P2:")
  print(f"  Rango con más muertos absolutos: {rango_max_muertos} ({muertos_edad[rango_max_muertos]:,} muertos)")
  print(f"  Rango con mayor tasa de fatalidad: {rango_max_tasa} ({tasa_fatal[rango_max_tasa]:.1f} muertos/1000 acc)")


# ============================================================
# PREGUNTA 3: Letalidad por Vehículo
# ============================================================

def p3_letalidad_vehiculo(df, df_alc):
  df_veh = df[df["vehiculo"].isin(["Automóvil", "Motocicleta", "Bicicleta"])].copy()
  stats_veh = df_veh.groupby("vehiculo").agg(
    accidentes=("total_muertos", "size"),
    muertos=("total_muertos", "sum"),
    heridos=("total_heridos", "sum"),
  ).reset_index()
  stats_veh["tasa_fatal_1k"] = (stats_veh["muertos"] / stats_veh["accidentes"] * 1000).round(2)
  stats_veh["tasa_heridos_1k"] = (stats_veh["heridos"] / stats_veh["accidentes"] * 1000).round(2)

  colors_veh = ["#3498db", "#e74c3c", "#2ecc71"]
  fig, axes = plt.subplots(1, 3, figsize=(18, 5))
  axes[0].bar(stats_veh["vehiculo"], stats_veh["accidentes"], color=colors_veh, edgecolor="white")
  axes[0].set_title("Total de accidentes por vehículo", fontsize=13)
  for i, v in enumerate(stats_veh["accidentes"]):
    axes[0].annotate(f"{v:,}", (i, v), ha="center", va="bottom", fontsize=10)
  axes[1].bar(stats_veh["vehiculo"], stats_veh["tasa_fatal_1k"], color=colors_veh, edgecolor="white")
  axes[1].set_title("Tasa de fatalidad por 1,000 acc", fontsize=13)
  for i, v in enumerate(stats_veh["tasa_fatal_1k"]):
    axes[1].annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=10)
  grav_veh = pd.crosstab(df_veh["vehiculo"], df_veh["gravedad"], normalize="index") * 100
  cols_g = [c for c in ["Fatal", "Con heridos", "Solo daños"] if c in grav_veh.columns]
  grav_veh[cols_g].plot(kind="bar", stacked=True, ax=axes[2],
    color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
  axes[2].set_title("Gravedad por vehículo (%)", fontsize=13)
  axes[2].tick_params(axis="x", rotation=0)
  axes[2].legend(title="Gravedad", bbox_to_anchor=(1.05, 1))
  plt.tight_layout()
  plt.show()

  # Scatter heridos vs muertos
  df_alc_veh = df_alc[df_alc["vehiculo"].isin(["Automóvil", "Motocicleta", "Bicicleta"])].copy()
  df_alc_veh_v = df_alc_veh[(df_alc_veh["total_heridos"] > 0) | (df_alc_veh["total_muertos"] > 0)]
  fig, axes = plt.subplots(1, 3, figsize=(18, 5))
  for i, veh in enumerate(["Automóvil", "Motocicleta", "Bicicleta"]):
    sub = df_alc_veh_v[df_alc_veh_v["vehiculo"] == veh]
    for alc, color, label in [("No", "#2ecc71", "Sin alcohol"), ("Sí", "#e74c3c", "Con alcohol")]:
      s = sub[sub["ALIENTO"] == alc]
      axes[i].scatter(s["total_heridos"], s["total_muertos"], alpha=0.6, s=20, color=color, label=label)
    axes[i].set_title(veh, fontsize=13)
    axes[i].set_xlabel("Heridos")
    axes[i].set_ylabel("Muertos")
    axes[i].legend()
  fig.suptitle("Heridos vs Muertos por vehículo: con vs sin alcohol", fontsize=14, y=1.02)
  plt.tight_layout()
  plt.show()

  # Tasas proporcionales
  colors_veh_dict = {"Automóvil": "#3498db", "Motocicleta": "#e74c3c", "Bicicleta": "#2ecc71"}
  fig, axes = plt.subplots(1, 2, figsize=(14, 5))
  axes[0].bar(stats_veh["vehiculo"], stats_veh["tasa_heridos_1k"],
    color=[colors_veh_dict[v] for v in stats_veh["vehiculo"]], edgecolor="white")
  axes[0].set_title("Tasa de heridos por 1,000 acc", fontsize=13)
  axes[0].set_ylabel("Heridos / 1,000 acc")
  for i, v in enumerate(stats_veh["tasa_heridos_1k"]):
    axes[0].annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=11)

  df_alc_veh2 = df_alc[df_alc["vehiculo"].isin(["Automóvil", "Motocicleta", "Bicicleta"])]
  alc_veh_rate = df_alc_veh2.groupby(["vehiculo", "ALIENTO"]).size().unstack(fill_value=0)
  alc_veh_rate["pct_alcohol"] = alc_veh_rate["Sí"] / (alc_veh_rate["Sí"] + alc_veh_rate["No"]) * 100
  alc_veh_rate["pct_alcohol"].plot(kind="bar", ax=axes[1],
    color=[colors_veh_dict.get(v, "gray") for v in alc_veh_rate.index], edgecolor="white")
  axes[1].set_title("% de accidentes con alcohol por vehículo", fontsize=13)
  axes[1].set_ylabel("% con alcohol")
  axes[1].tick_params(axis="x", rotation=0)
  for p in axes[1].patches:
    axes[1].annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width()/2, p.get_height()),
      ha="center", va="bottom", fontsize=10)
  plt.tight_layout()
  plt.show()

  # Respuesta
  veh_max = stats_veh.loc[stats_veh["tasa_fatal_1k"].idxmax()]
  print("RESPUESTA P3:")
  print(stats_veh[["vehiculo", "tasa_fatal_1k", "tasa_heridos_1k"]].to_string(index=False))
  print(f"\n  Vehículo más letal: {veh_max['vehiculo']} ({veh_max['tasa_fatal_1k']:.1f} muertos/1000 acc)")


# ============================================================
# PREGUNTA 4: Fuga y Gravedad
# ============================================================

def p4_fuga_gravedad(df):
  fig, axes = plt.subplots(1, 2, figsize=(14, 5))

  grav_fuga = pd.crosstab(
    df["fuga_proxy"].map({1: "Se fugó", 0: "No se fugó"}),
    df["gravedad"], normalize="index"
  ) * 100
  cols_g = [c for c in ["Fatal", "Con heridos", "Solo daños"] if c in grav_fuga.columns]
  grav_fuga[cols_g].plot(kind="bar", stacked=True, ax=axes[0],
    color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
  axes[0].set_title("Gravedad: fuga vs no fuga", fontsize=13)
  axes[0].set_ylabel("Porcentaje")
  axes[0].tick_params(axis="x", rotation=0)
  axes[0].legend(title="Gravedad")

  victimas_fuga = df.groupby("fuga_proxy").agg(
    prom_muertos=("total_muertos", "mean"),
    prom_heridos=("total_heridos", "mean"),
  ).reset_index()
  victimas_fuga["fuga_proxy"] = victimas_fuga["fuga_proxy"].map({1: "Se fugó", 0: "No se fugó"})

  x = np.arange(len(victimas_fuga))
  w = 0.35
  axes[1].bar(x - w/2, victimas_fuga["prom_muertos"], w, label="Prom. muertos", color="#e74c3c")
  axes[1].bar(x + w/2, victimas_fuga["prom_heridos"], w, label="Prom. heridos", color="#f39c12")
  axes[1].set_xticks(x)
  axes[1].set_xticklabels(victimas_fuga["fuga_proxy"])
  axes[1].set_title("Promedio de víctimas por accidente", fontsize=13)
  axes[1].set_ylabel("Promedio")
  axes[1].legend()
  plt.tight_layout()
  plt.show()

  print("RESPUESTA P4:")
  print(victimas_fuga.to_string(index=False))
  print(f"\nGravedad (%):")
  print(grav_fuga.round(1).to_string())


# ============================================================
# PREGUNTA 5: Factor Alcohol
# ============================================================

def p5_factor_alcohol(df_alc, dias_order):
  # Panorama general
  fig, axes = plt.subplots(1, 3, figsize=(18, 5))

  alc_counts = df_alc["ALIENTO"].value_counts()
  axes[0].pie(alc_counts, labels=alc_counts.index, autopct="%1.1f%%",
    colors=["#2ecc71", "#e74c3c"], startangle=90, textprops={"fontsize": 12})
  axes[0].set_title("Proporción con/sin alcohol", fontsize=13)

  grav_alc = pd.crosstab(df_alc["ALIENTO"], df_alc["gravedad"], normalize="index") * 100
  cols_g = [c for c in ["Fatal", "Con heridos", "Solo daños"] if c in grav_alc.columns]
  grav_alc[cols_g].plot(kind="bar", stacked=True, ax=axes[1],
    color=["#e74c3c", "#f39c12", "#2ecc71"], edgecolor="white")
  axes[1].set_title("Gravedad: con vs sin alcohol (%)", fontsize=13)
  axes[1].set_ylabel("Porcentaje")
  axes[1].tick_params(axis="x", rotation=0)
  axes[1].legend(title="Gravedad")

  victimas_alc = df_alc.groupby("ALIENTO").agg(
    prom_muertos=("total_muertos", "mean"),
    prom_heridos=("total_heridos", "mean"),
  ).reset_index()
  x = np.arange(len(victimas_alc))
  w = 0.35
  axes[2].bar(x - w/2, victimas_alc["prom_muertos"], w, label="Prom. muertos", color="#e74c3c")
  axes[2].bar(x + w/2, victimas_alc["prom_heridos"], w, label="Prom. heridos", color="#f39c12")
  axes[2].set_xticks(x)
  axes[2].set_xticklabels(victimas_alc["ALIENTO"])
  axes[2].set_title("Promedio de víctimas", fontsize=13)
  axes[2].set_ylabel("Promedio")
  axes[2].legend()
  plt.tight_layout()
  plt.show()

  # Por hora
  fig, ax = plt.subplots(figsize=(14, 5))
  alc_hora = df_alc.groupby(["ID_HORA", "ALIENTO"]).size().unstack(fill_value=0)
  alc_hora["pct_alcohol"] = alc_hora["Sí"] / (alc_hora["Sí"] + alc_hora["No"]) * 100
  ax.bar(alc_hora.index, alc_hora["No"], label="Sin alcohol", color="#2ecc71", alpha=0.7)
  ax.bar(alc_hora.index, alc_hora["Sí"], bottom=alc_hora["No"], label="Con alcohol", color="#e74c3c", alpha=0.7)
  ax2 = ax.twinx()
  ax2.plot(alc_hora.index, alc_hora["pct_alcohol"], color="#8e44ad", linewidth=2.5, marker="o", markersize=5, label="% con alcohol")
  ax2.set_ylabel("% con alcohol", color="#8e44ad")
  ax2.tick_params(axis="y", labelcolor="#8e44ad")
  ax.set_title("Accidentes por hora: con vs sin alcohol", fontsize=14)
  ax.set_xlabel("Hora del día")
  ax.set_ylabel("Cantidad de accidentes")
  ax.set_xticks(range(0, 24))
  ax.legend(loc="upper left")
  ax2.legend(loc="upper right")
  plt.tight_layout()
  plt.show()

  # Por día
  alc_dia = df_alc.groupby(["dia_norm", "ALIENTO"]).size().unstack(fill_value=0)
  alc_dia = alc_dia.reindex([d for d in dias_order if d in alc_dia.index])
  fig, ax = plt.subplots(figsize=(12, 5))
  ax.fill_between(range(len(alc_dia)), alc_dia["No"], label="Sin alcohol", alpha=0.6, color="#2ecc71")
  ax.fill_between(range(len(alc_dia)), alc_dia["No"], alc_dia["No"] + alc_dia["Sí"],
    label="Con alcohol", alpha=0.6, color="#e74c3c")
  ax.set_xticks(range(len(alc_dia)))
  ax.set_xticklabels(alc_dia.index, rotation=45)
  ax.set_title("Accidentes por día de la semana (área apilada)", fontsize=13)
  ax.set_ylabel("Cantidad de accidentes")
  ax.legend()
  plt.tight_layout()
  plt.show()

  # Evolución temporal
  fig, ax = plt.subplots(figsize=(14, 5))
  alc_anio = df_alc.groupby(["ANIO", "ALIENTO"]).size().unstack(fill_value=0)
  alc_anio["pct_alcohol"] = alc_anio["Sí"] / (alc_anio["Sí"] + alc_anio["No"]) * 100
  ax.plot(alc_anio.index, alc_anio["pct_alcohol"], marker="o", linewidth=2.5, color="#e74c3c", markersize=6)
  ax.fill_between(alc_anio.index, alc_anio["pct_alcohol"], alpha=0.15, color="#e74c3c")
  ax.set_title("Evolución del % de accidentes con alcohol en Jalisco", fontsize=14)
  ax.set_xlabel("Año")
  ax.set_ylabel("% con alcohol")
  ax.set_xticks(alc_anio.index[::2])
  plt.tight_layout()
  plt.show()

  # Por tipo de accidente
  top_5_tipos = df_alc["TIPACCID"].value_counts().head(5).index
  df_alc_tipos = df_alc[df_alc["TIPACCID"].isin(top_5_tipos)]
  alc_tipo = df_alc_tipos.groupby(["TIPACCID", "ALIENTO"]).size().unstack(fill_value=0)
  alc_tipo["pct_alcohol"] = alc_tipo["Sí"] / (alc_tipo["Sí"] + alc_tipo["No"]) * 100
  alc_tipo = alc_tipo.sort_values("pct_alcohol", ascending=True)
  fig, ax = plt.subplots(figsize=(12, 5))
  alc_tipo["pct_alcohol"].plot(kind="barh", ax=ax, color="#e74c3c", edgecolor="white")
  ax.set_title("% con alcohol por tipo de accidente (top 5)", fontsize=13)
  ax.set_xlabel("% con alcohol")
  ax.set_ylabel("")
  for p in ax.patches:
    ax.annotate(f"{p.get_width():.1f}%", (p.get_width(), p.get_y() + p.get_height()/2),
      ha="left", va="center", fontsize=10)
  plt.tight_layout()
  plt.show()

  # Heatmap hora vs día
  df_alc_si = df_alc[df_alc["ALIENTO"] == "Sí"].copy()
  df_alc_si["dia_norm"] = df_alc_si["DIASEMANA"].str.strip().str.capitalize()
  heatmap_data = pd.crosstab(df_alc_si["ID_HORA"], df_alc_si["dia_norm"])
  heatmap_data = heatmap_data.reindex(columns=[d for d in dias_order if d in heatmap_data.columns])
  fig, ax = plt.subplots(figsize=(12, 8))
  im = ax.imshow(heatmap_data.values, cmap="YlOrRd", aspect="auto", interpolation="nearest")
  ax.set_xticks(range(len(heatmap_data.columns)))
  ax.set_xticklabels(heatmap_data.columns)
  ax.set_yticks(range(len(heatmap_data.index)))
  ax.set_yticklabels(heatmap_data.index)
  ax.set_title("Concentración de accidentes con alcohol: Hora vs Día", fontsize=14)
  ax.set_xlabel("Día de la semana")
  ax.set_ylabel("Hora del día")
  plt.colorbar(im, ax=ax, label="Accidentes con alcohol")
  plt.tight_layout()
  plt.show()

  # Scatter hora vs edad
  df_scatter = df_alc_si.dropna(subset=["ID_EDAD"]).copy()
  fig, ax = plt.subplots(figsize=(14, 6))
  ax.scatter(df_scatter["ID_HORA"], df_scatter["ID_EDAD"], alpha=0.5, s=15, color="#e74c3c")
  ax.set_title("Hora vs Edad en accidentes con alcohol", fontsize=14)
  ax.set_xlabel("Hora del día")
  ax.set_ylabel("Edad")
  ax.set_xticks(range(0, 24))
  plt.tight_layout()
  plt.show()

  # Por mes
  alc_mes = df_alc.groupby(["MES", "ALIENTO"]).size().unstack(fill_value=0)
  alc_mes["pct_alcohol"] = alc_mes["Sí"] / (alc_mes["Sí"] + alc_mes["No"]) * 100
  meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
  fig, ax = plt.subplots(figsize=(12, 5))
  ax.bar(range(1, 13), alc_mes["pct_alcohol"], color="#e74c3c", edgecolor="white")
  ax.set_xticks(range(1, 13))
  ax.set_xticklabels(meses)
  ax.set_title("% de accidentes con alcohol por mes", fontsize=13)
  ax.set_ylabel("% con alcohol")
  for i, v in enumerate(alc_mes["pct_alcohol"]):
    ax.annotate(f"{v:.1f}%", (i + 1, v), ha="center", va="bottom", fontsize=9)
  plt.tight_layout()
  plt.show()

  # Respuesta
  print("RESPUESTA P5:")
  print(victimas_alc.to_string(index=False))
  print(f"\nGravedad (%):")
  print(grav_alc.round(1).to_string())
  alc_pct = df_alc["ALIENTO"].value_counts(normalize=True).get("Sí", 0) * 100
  print(f"\nProporción total con alcohol: {alc_pct:.1f}%")


# ============================================================
# MAPA DE CALOR GEOGRÁFICO
# ============================================================

def mapa_calor_geografico():
  df_mapa = pd.read_csv(DATA_PROCESSED / "siniestralimap_cleaned.csv", low_memory=False)
  df_mapa = df_mapa.dropna(subset=["x", "y"]).copy()
  df_mapa["x"] = pd.to_numeric(df_mapa["x"], errors="coerce")
  df_mapa["y"] = pd.to_numeric(df_mapa["y"], errors="coerce")
  df_mapa = df_mapa.dropna(subset=["x", "y"])
  print(f"Siniestralimap con coordenadas: {len(df_mapa):,} filas")

  # General
  fig, ax = plt.subplots(figsize=(12, 10))
  hb = ax.hexbin(df_mapa["x"], df_mapa["y"], gridsize=80, cmap="YlOrRd", mincnt=1, edgecolors="none")
  ax.set_title("Mapa de calor: siniestros viales en el AMG", fontsize=14)
  ax.set_xlabel("Longitud")
  ax.set_ylabel("Latitud")
  ax.set_facecolor("#f0f0f0")
  ax.set_aspect("equal")
  plt.colorbar(hb, ax=ax, label="Cantidad de siniestros")
  plt.tight_layout()
  plt.show()

  # Por consecuencia
  fig, axes = plt.subplots(1, 3, figsize=(20, 8))
  consecuencias = ["Ileso", "Lesionado", "Fallecido"]
  cmaps = ["Blues", "YlOrBr", "Reds"]
  for i, (cons, cmap) in enumerate(zip(consecuencias, cmaps)):
    sub = df_mapa[df_mapa["consecuencia"] == cons]
    if len(sub) > 0:
      hb = axes[i].hexbin(sub["x"], sub["y"], gridsize=60, cmap=cmap, mincnt=1, edgecolors="none")
      plt.colorbar(hb, ax=axes[i], label="Siniestros")
    axes[i].set_title(f"{cons} ({len(sub):,})", fontsize=13)
    axes[i].set_xlabel("Longitud")
    axes[i].set_ylabel("Latitud")
    axes[i].set_facecolor("#f0f0f0")
    axes[i].set_aspect("equal")
  fig.suptitle("Mapa de calor por consecuencia del siniestro", fontsize=14, y=1.02)
  plt.tight_layout()
  plt.show()


# ============================================================
# EJECUTAR TODO
# ============================================================

def run_analysis():
  print("Cargando datos...")
  df = cargar_datos()
  print(f"ATUF Master: {len(df):,} filas x {len(df.columns)} columnas")

  df, df_alc, df_sexo, dias_order = preparar_variables(df)

  print("\n" + "=" * 60)
  print("PREGUNTA 1: Género y Causa")
  print("=" * 60)
  p1_genero_causa(df_sexo, df_alc)

  print("\n" + "=" * 60)
  print("PREGUNTA 2: Edad y Fatalidad")
  print("=" * 60)
  p2_edad_fatalidad(df, df_alc)

  print("\n" + "=" * 60)
  print("PREGUNTA 3: Letalidad por Vehículo")
  print("=" * 60)
  p3_letalidad_vehiculo(df, df_alc)

  print("\n" + "=" * 60)
  print("PREGUNTA 4: Fuga y Gravedad")
  print("=" * 60)
  p4_fuga_gravedad(df)

  print("\n" + "=" * 60)
  print("PREGUNTA 5: Factor Alcohol")
  print("=" * 60)
  p5_factor_alcohol(df_alc, dias_order)

  print("\n" + "=" * 60)
  print("MAPA DE CALOR GEOGRÁFICO")
  print("=" * 60)
  mapa_calor_geografico()

  print("\nAnálisis completo.")
  plt.ioff()  # Desactivar modo interactivo
  plt.show()  # Mantener todas las ventanas abiertas hasta cerrar
