import pandas as pd
import re
import math
import os
os.environ['OPT_NUM_THREADS'] = '1'
os.environ['LOKY_MAX_CPU_COUNT'] = '2'
import numpy as np  
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

constellation_map = {
    "Andromeda":1, "Antlia":2, "Apus":3, "Aquarius":4, "Aquila":5,
    "Ara":6, "Aries":7, "Auriga":8, "Bootes":9, "Caelum":10,
    "Camelopardalis":11, "Cancer":12, "Canes Venatici":13, "Canis Major":14, "Canis Minor":15,
    "Capricornus":16, "Carina":17, "Cassiopeia":18, "Centaurus":19, "Cepheus":20,
    "Cetus":21, "Chamaeleon":22, "Circinus":23, "Columba":24, "Coma Berenices":25,
    "Corona Australis":26, "Corona Australis":27, "Corvus":28, "Crater":29, "Crux":30,
    "Cygnus":31, "Delphinus":32, "Dorado":33, "Draco":34, "Equuleus":35,
    "Eridanus":36, "Fornax":37, "Gemini":38, "Grus":39, "Hercules":40,
    "Horologium":41, "Hydra":42, "Hydrus":43, "Indus":44, "Lacerta":45,
    "Leo":46, "Leo Minor":47, "Lepus":48, "Libra":49, "Lupus":50,
    "Lynx":51, "Lyra":52, "Mensa":53, "Microscopium":54, "Monoceros":55,
    "Musca":56, "Norma":57, "Octans":58, "Ophiuchus":59, "Orion":60,
    "Pavo":61, "Pegasus":62, "Perseus":63, "Phoenix":64, "Pictor":65,
    "Pisces":66, "Piscis Austrinus":67, "Puppis":68, "Pyxis":69, "Reticulum":70,
    "Sagitta":71, "Sagittarius":72, "Scorpius":73, "Sculptor":74, "Scutum":75,
    "Serpens":76, "Sextans":77, "Taurus":78, "Telescopium":79, "Triangulum":80,
    "Triangulum Australe":81, "Tucana":82, "Ursa Major":83, "Ursa Minor":84,
    "Vela":85, "Virgo":86, "Volans":87, "Vulpecula":88, 
}

def ra_to_rad(ra_str):
    h, m, s = map(float, re.findall(r"[\d.]+", ra_str))
    ra_hours = h + m / 60 + s / 3600
    return ra_hours * math.pi / 12

def dec_to_rad(dec_str):
    sign = -1 if dec_str.strip().startswith('−') else 1
    d, m, s = map(float, re.findall(r"[\d.]+", dec_str))
    dec_deg = d + m / 60 + s / 3600
    return sign * dec_deg * math.pi / 180

def radec_to_cartesian(ra_rad, dec_rad):
    x = math.cos(dec_rad) * math.cos(ra_rad)
    y = math.cos(dec_rad) * math.sin(ra_rad)
    z = math.sin(dec_rad)
    return x, y, z


# Data Preprocessing: 
#   drop rows with missing coordinates or constellation names
#   rescale spherical coordinates to Euclidean coordinates
#   Standardize the data vectors to have mean=0 and variance=1
def preprocess_data(data):
    print("Cleaning dataset...\n")
    columns_to_keep = ['Constellation', 'Right Ascension', 'Declination']
    data_filt = data[columns_to_keep]
    data_filt = data_filt.dropna(subset=["Constellation", "Right Ascension", "Declination"])
    data_filt["ra_rad"] = data_filt["Right Ascension"].apply(ra_to_rad)
    data_filt["dec_rad"] = data_filt["Declination"].apply(dec_to_rad)
    data_filt[["x", "y", "z"]] = data_filt.apply(
        lambda r: pd.Series(
            radec_to_cartesian(r.ra_rad, r.dec_rad)
        ),
        axis=1
    )
    data_filt["Constellation"] = data_filt["Constellation"].map(constellation_map)
    print("Data Preprocessing Complete\n")
    return data_filt

def plot_original_constellations(data):
    print("Plotting Original Constellations...\n")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        data["x"], 
        data["y"], 
        data["z"],
        c=data["Constellation"],
        cmap="tab20"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Original Constellations")
    ax.set_box_aspect((1,1,1))
    plt.show()

def plot_single_constellation(data, constellation):
    print(f"Plotting {constellation}...\n")
    constellation_id = constellation_map.get(constellation)
    if constellation_id is None:
        print(f"Constellation {constellation} not found in the map.\n")
        return
    data_filt = data[data["Constellation"] == constellation_id]
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        data_filt["x"],
        data_filt["y"],
        data_filt["z"],
        c='blue',
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Constellation: " + constellation)
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_box_aspect((1,1,1))
    plt.show()
    return

    
    



# Cluster Optimatization and Plotting:
def optimize_and_plot_clusters(data):
    print("Finding Optimal Number of Clusters...\n")
    columns_to_keep = ['x', 'y', 'z']
    df = data[columns_to_keep]

    sse = []
    sil_scores = []
    for k in range (50, 75):
        print(f"Running with {k} clusters...\n")
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(df)
        sse.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(df, kmeans.labels_))
    # Plotting Elbow graph and Silhoette Scores
    print("Plotting Results...\n")
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(range(50,75), sse, marker='o')
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of Clusters')
    plt.ylabel('SSE')

    plt.subplot(1, 2, 2)
    plt.plot(range(50, 75), sil_scores, marker='o')
    plt.title('Silhouette Score For Different k')
    plt.xlabel('Number of clusters')
    plt.ylabel('Silhouette Score')
    plt.show()

# K-Means Clustering:
def kmeans_clustering(data, n_clusters):
    columns_to_keep = ['x', 'y', 'z']
    df = data[columns_to_keep]
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(df)
    data['kmeans_cluster'] = kmeans.labels_
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        data["x"], 
        data["y"], 
        data["z"],
        c=data["kmeans_cluster"],
        cmap="tab20"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("KMeans Constellations")
    ax.set_box_aspect((1,1,1))
    plt.show()

# K-Means Spherical Implementation:


# Density-Based Clustering (DBSCAN):
def dbscan_clustering(data, eps, min_samples):
    columns_to_keep = ['x', 'y', 'z']
    df = data[columns_to_keep]
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    dbscan_labels = dbscan.fit_predict(df)
    df['dbscan_cluster'] = dbscan_labels
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        df["x"], 
        df["y"], 
        df["z"],
        c=df["dbscan_cluster"],
        cmap="tab20"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Density (DBSCAN) Constellations Clusters")
    ax.set_box_aspect((1,1,1))
    plt.show()

# Hierarchical Clustering Dendrogram:
def hier_clustering(data, met, distance):
    columns_to_keep = ['x', 'y', 'z']
    df = data[columns_to_keep]
    Z = linkage(df, method=met)
    plt.figure(figsize=(10,5))
    dendrogram(Z)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Stars")
    plt.ylabel("Distance")
    plt.show()
    df["hier_cluster"] = fcluster(Z, t=distance, criterion="distance")
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(
        df["x"], 
        df["y"], 
        df["z"],
        c=df["hier_cluster"],
        cmap="tab20"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Hierarchical Constellations Clusters")
    ax.set_box_aspect((1,1,1))
    plt.show()
    

def main():
    # Importing
    print("Importing constellation dataset...\n")
    df = pd.read_csv('constellations.csv')
    print(type(df))
    print("Import Complete\n")
    # Preprocessing
    df_constellations = preprocess_data(df)
    # Plot original Constellations
    plot_original_constellations(df_constellations)
    # Plot single Constellation
    plot_single_constellation(df_constellations, "Orion")
    plot_single_constellation(df_constellations, "Ursa Major")
    plot_single_constellation(df_constellations, "Bootes")
    # Clustering and Plotting
    #optimize_and_plot_clusters(df_constellations)
    #kmeans_clustering(df_constellations, 55)
    #dbscan_clustering(df_constellations, 0.5, 5)
    #hier_clustering(df_constellations, "ward", 10)




main()
