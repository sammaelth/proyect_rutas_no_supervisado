import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Cargar fuente de datos (mismo dataset del corredor Portal Sur - Héroes)
df = pd.read_csv("datos_transporte.csv")
print("=== PRIMEROS 5 REGISTROS DEL DATASET ORIGINAL ===")
print(df.head(), "\n")

# 2. Seleccionar variables numéricas operativas (SIN etiqueta supervisada)
caracteristicas = ["hora_dia", "pasajeros_estimados", "tiempo_viaje_min"]
X = df[caracteristicas]

# 3. Estandarizar los datos (fundamental para distancias en K-Means)
escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)

# 4. Evaluar método del codo (inercia) y coeficiente de silueta para k = 2, 3, 4
print("=== EVALUACION DEL NUMERO OPTIMO DE CLUSTERS (K) ===")
for k in [2, 3, 4]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas = km.fit_predict(X_escalado)
    silueta = silhouette_score(X_escalado, etiquetas)
    print(f"k = {k} -> Inercia: {km.inertia_:.2f} | Coeficiente de Silueta: {silueta:.4f}")
print()

# 5. Entrenar modelo final K-Means con k = 3 perfiles operativos
kmeans_final = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans_final.fit_predict(X_escalado)

# 6. Mostrar resumen e interpretación de cada grupo descubierto
print("=== CANTIDAD DE VIAJES POR CLUSTER ===")
print(df["cluster"].value_counts().sort_index(), "\n")

print("=== PROMEDIOS DE CADA CLUSTER (CENTROIDES REALES) ===")
resumen_clusters = df.groupby("cluster")[caracteristicas].mean().round(2)
print(resumen_clusters, "\n")

# 7. Guardar dataset enriquecido con los grupos descubiertos
df.to_csv("datos_transporte_clusters.csv", index=False)
print("Archivo 'datos_transporte_clusters.csv' guardado correctamente.")

# 8. Asignar un nuevo viaje sin etiqueta a uno de los grupos descubiertos
nuevo_viaje = pd.DataFrame([{
    "hora_dia": 7,
    "pasajeros_estimados": 210,
    "tiempo_viaje_min": 42.5,
}])
nuevo_viaje_escalado = escalador.transform(nuevo_viaje)
cluster_asignado = kmeans_final.predict(nuevo_viaje_escalado)[0]

print(f"\n=== ASIGNACION DE NUEVO VIAJE (7:00 AM, 210 pasajeros, 42.5 min) ===")
print(f"El viaje pertenece al Cluster: {cluster_asignado}")