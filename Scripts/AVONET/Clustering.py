import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use("seaborn-v0_8")
plt.close('all')
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import umap
from scipy.cluster.hierarchy import linkage, dendrogram,cophenet
from scipy.spatial.distance import pdist
from scipy.cluster import hierarchy
from scipy.cluster.hierarchy import fcluster


df = pd.read_excel('C:/Users/tanvi/OneDrive/Documents/GitHub/Py/Data/Avonet.xlsx')

X = df[['Beak.Length_Culmen', 'Beak.Length_Nares', 'Beak.Width', 'Beak.Depth', 'Tarsus.Length', 'Wing.Length', 'Kipps.Distance', 'Secondary1', 'Hand-Wing.Index', 'Tail.Length', 'Mass']]

#impute missing values
imputer = SimpleImputer(strategy= 'mean')
X_imputed = imputer.fit_transform(X)

X_imputed_df = pd.DataFrame(X_imputed, columns=X.columns)

#Data exploration

#looking for outliers and distribution
trait_names = [
    'Beak.Length_Culmen', 'Beak.Length_Nares', 'Beak.Width', 'Beak.Depth', 
    'Tarsus.Length', 'Wing.Length', 'Kipps.Distance', 'Secondary1', 
    'Hand-Wing.Index', 'Tail.Length', 'Mass'
]
fig, axes = plt.subplots(nrows=11, ncols=2, figsize=(14, 55))

for i, trait in enumerate(trait_names):
    sns.histplot(
        X_imputed_df[trait], 
        kde=True, 
        ax=axes[i, 0], 
    )
    axes[i, 0].set_title(f'Distribution: {trait}', pad=15, fontweight='bold')
    axes[i, 0].set_ylabel('Frequency')
    
    sns.boxplot(
        x=X_imputed_df[trait], 
        ax=axes[i, 1], 
        fliersize=3,        
        linewidth=1.5
    )
    axes[i, 1].set_title(f'Outliers: {trait}', pad=15, fontweight='bold')
    
plt.subplots_adjust(hspace=0.6, wspace=0.3)
plt.show()

#scale data 
X_scaled = StandardScaler().fit_transform(X_imputed)

#extract numeric columns for PCA and clustering
Final_df = pd.DataFrame(X_scaled, columns= X.columns)

#looking for multicollinearity
#sns.pairplot(df[Final_df])
#plt.show()

#PCA
pca = PCA(n_components=11)
pca_data = pca.fit_transform(Final_df)
pc_names = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8', 'PC9', 'PC10', 'PC11']
pca_df = pd.DataFrame(pca_data, columns = pc_names)
pca_df['Trophic Niche'] = df['Trophic.Niche'].values

print(pca.explained_variance_ratio_)

#first PC explains ~60% of the variance. first four PCs explain 90% of the variance.
#PCA plot
# Plot the variance explained by each component
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, 12), 
    pca.explained_variance_ratio_ * 100, 
    marker='o', 
    linestyle='-', 
    color='navy',
    linewidth=2
)
plt.title('Variance Explained by Principal Components', fontsize=14, pad=15)
plt.xlabel('Principal Component', fontsize=12)
plt.ylabel('Percentage of Variance Explained (%)', fontsize=12)
plt.xticks(range(1, 12))
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

#The PC1 vs PC2 Scatter Plot
plt.figure(figsize=(10, 8))
sns.scatterplot(
    x='PC1', 
    y='PC2', 
    hue='Trophic Niche', 
    palette='Set2',  
    data=pca_df, 
    s=15,                
    alpha=0.6,           
    edgecolor=None
)
plt.title('Avian Morphospace: PC1 vs PC2', fontsize=14)
plt.xlabel('Principal Component 1 (Overall Size)', fontsize=12)
plt.ylabel('Principal Component 2 (Shape Proportions)', fontsize=12)
plt.legend(title='Trophic Niche',title_fontsize=14, fontsize=13, bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()


#K-means clustering
#start with choosing optimal no. of clusters through silhouette method
clustering_data = pca_df.iloc[:, 0:4]
k_values = range(2, 11)
silhouette_scores = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    cluster_labels = kmeans.fit_predict(clustering_data)
    score = silhouette_score(clustering_data, cluster_labels)
    silhouette_scores.append(score)

plt.plot(k_values, silhouette_scores, marker='o')
plt.xlabel('No. of Clusters')
plt.ylabel('Silhouette Score')
plt.show()#highest peak at 2, then 4 and 6. 2 is too low, going with 4 and 6. 

#Running K-means
#4 clusters
kmeans_4 = KMeans(n_clusters=4, init='k-means++', random_state=42)
labels_4 = kmeans_4.fit_predict(clustering_data)

#6 clusters
kmeans_6 = KMeans(n_clusters=6, init='k-means++', n_init='auto', random_state=42)
labels_6 = kmeans_6.fit_predict(clustering_data)

df['Cluster_4'] = labels_4
df['Cluster_6'] = labels_6

#Comparing clusters using ARI or Adjusted Rand Index
text_columns = ['Habitat', 'Trophic.Level', 'Trophic.Niche', 'Primary.Lifestyle']
cluster_columns = ['Cluster_4', 'Cluster_6']

for cluster in cluster_columns:
    print(f"\nScores for {cluster}:")
    for text_col in text_columns:
        temp_df = df[[cluster, text_col]].dropna()
        ari_score = adjusted_rand_score(temp_df[text_col], temp_df[cluster])
        print(f"{text_col}: {ari_score:.4f}")
#Cluster 6 has higher ARI scores than cluster 4. Trophic Niche and Primary lifestyle are best explained. Dropping others. 

#Cross-tabulation table 
print(f"\nCross-tabulation: Cluster_6 vs Trophic Niche")
crosstab_table_1 = pd.crosstab(df['Cluster_6'], df['Trophic.Niche'])
print(crosstab_table_1)

print(f"\nCross-tabulation: Cluster_6 vs Primary Lifestyle")
crosstab_table_2 = pd.crosstab(df['Cluster_6'], df['Primary.Lifestyle'])
print(crosstab_table_2)

fit = umap.UMAP(n_neighbors=15, min_dist=0.1) #default values 
embedding = fit.fit_transform(X_scaled)
df['umap_1'] = embedding[:, 0]
df['umap_2'] = embedding[:, 1]

#the prototype bird for each cluster
cluster_profiles = df.groupby('Cluster_6')[['Beak.Length_Culmen', 'Beak.Width', 'Wing.Length', 'Mass', 'Tail.Length']].mean()
cluster_profiles['Count'] = df['Cluster_6'].value_counts()
print("cluster profiles", cluster_profiles)

#UMAP Visualization
names = {
    0: "Small Perching Birds; Songbirds",
    1: "Medium-sized Generalists",
    2: "Large Wading and Water Birds",
    3: "Large Flightless Birds",
    4: "Large Canopy Birds",
    5: "Small Aerial and Nectar-Specialists"
}
df['Cluster Names'] = df['Cluster_6'].map(names)

my_colors = {
    "Small Perching Birds; Songbirds": "darkred",
    "Medium-sized Generalists": "navy",
    "Large Wading and Water Birds": "deepskyblue",
    "Large Flightless Birds": "gold",
    "Large Canopy Birds": "forestgreen",
    "Small Aerial and Nectar-Specialists": "darkmagenta"
}

plot_order = {
    0: 1,  # Songbirds
    1: 2,  # Medium Generalists
    4: 3,  # Canopy Birds
    5: 4,  # Nectar Specialists
    2: 5,  # Wading Birds
    3: 6   # Flightless Giants 
} #reordering mapping order so smaller clusters don't get swallowed by the bigger ones. 

df['Plot_Priority'] = df['Cluster_6'].map(plot_order)
df_sorted = df.sort_values(by='Plot_Priority', ascending=True)

fig, ax = plt.subplots(figsize=(16, 11))
plot = sns.scatterplot(
    data=df_sorted, 
    x='umap_1', 
    y='umap_2', 
    hue='Cluster Names', 
    palette=my_colors, 
    s=25,          
    alpha=0.7,     
    edgecolor='w',
    linewidth = 0.2
)

plt.title('Avian Morphospace: Functional Grouping by Ecological Niche', fontsize=22, pad=8)
plt.xlabel('UMAP Dimension 1', fontsize=14)
plt.ylabel('UMAP Dimension 2', fontsize=14)

plt.legend(
    title='Bird Functional Groups', 
    title_fontsize=16, 
    fontsize=13, 
    bbox_to_anchor=(1, 1), 
    loc='upper left', 
    markerscale=2.5
)
plt.tight_layout()
plt.show()


#Hierarchical Clustering

#Calculating Cophenetic Correlational Distances for complete, average, and ward linkage types

#use pdist to calculate pairwise distances between observations
dist = pdist(X_scaled)#all 11 variables 
dist1 = pdist(clustering_data)#top 4 PCs

#linkage matrices 
methods = ['ward', 'average' ,'complete']
results = {}

for m in methods:
    Z = linkage(dist, method = m)
    c, c_distances = cophenet(Z, dist)

    results[m] = c
    print(f"{m} Coefficient = {c:.4f}")

#Avergae linkage is the best by far
Z_avg = linkage(dist1, method = 'average')
   
#creating a dendrogram
plt.rcParams['lines.linewidth'] = 1.5 
fig, ax = plt.subplots(figsize=(12, 12))

dendrogram(
    Z_avg,
    truncate_mode='lastp', 
    p=40,
    leaf_rotation=45.,
    leaf_font_size=11.,
    show_contracted=True,
    color_threshold=8,
    above_threshold_color='grey'  
)

plt.axhline(y=8, color='red', linestyle='--', alpha=0.7) 
plt.title('Hierarchical Clustering of Avian Morphospace', fontsize=18)
plt.xlabel('Cluster Size', fontsize=12)
plt.ylabel('Morphological Distance', fontsize=12)
plt.subplots_adjust(bottom=0.3)
plt.show()

#cutting off dendrogram at y = 8, which was identified visually
hlabels = fcluster(Z_avg, t=8, criterion='distance')
df['hlabels'] = hlabels

#Run ARI between bird orders and h clusters
h_ari = adjusted_rand_score(df['Order'], df['hlabels'])
print(f"Hierarchical Clustering ARI vs Orders): {h_ari:.4f}")

#Cross-tabulate with taxonomic order
#taxonomic_comparison = pd.crosstab(df['hlabels'], df['Order'])
#taxonomic_comparison.to_csv('Morphological_Clusters_vs_Taxonomy.csv')