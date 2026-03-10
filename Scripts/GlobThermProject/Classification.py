
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use("seaborn-v0_8")
from sklearn.calibration import cross_val_predict
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import KFold
from sklearn.model_selection import learning_curve
from sklearn.metrics import confusion_matrix, classification_report, f1_score, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC  
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

df = pd.read_csv('globtherm.csv')
#df['tmin'] = df['tmin'].fillna(df.groupby('Class')['tmin'].transform('mean'))

encoder = OneHotEncoder(sparse_output=False)
one_hot_encoded = encoder.fit_transform(df[['Taxon']])
one_hot_df = pd.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(['Taxon']))
df_encoded = pd.concat([df, one_hot_df], axis=1)
df_encoded = df_encoded.drop(['Taxon'], axis = 1)

#separate features and labels
X = df_encoded.drop(['tmax', 'tmin'], axis = 1)
y = df_encoded[['tmax', 'tmin']]

#Calculating thermal range and risk bins
y_range = y['tmax'] - y['tmin']
labels = ['Low Risk', 'Medium Risk', 'High Risk']
y_binned = pd.qcut(y_range, q=3, labels=[2, 1, 0])
plt.hist(y_range) #close enough to normal
plt.show()
print(y_binned.value_counts()) #very balanced 


kf = KFold(n_splits=5, shuffle=True, random_state=42)
#intial RF model
rf_class_pipe = Pipeline([
    ('scaler', RobustScaler()),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
])

rf_param_grid = {
    'rf__n_estimators': [100, 300, 500],
    'rf__max_depth': [5, 8, 12, 20],
    'rf__max_features': ['sqrt', 'log2', None]
}

rf_grid = GridSearchCV(rf_class_pipe, rf_param_grid, cv=kf, scoring='f1_macro', n_jobs=-1)
rf_grid.fit(X, y_binned)

print(f"Best RF Parameters: {rf_grid.best_params_}")
print(f"Best RF F1-Score: {rf_grid.best_score_:.3f}")


rf_class_pipe_final = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(n_estimators=100, max_features = "sqrt", max_depth = 12, random_state=42))
])

y_pred_rf = cross_val_predict(rf_class_pipe_final, X, y_binned, cv=kf)


# RF Results
print("Random Forest Classification Report:")
print(classification_report(y_binned, y_pred_rf, target_names=labels))

rf_accuracy = accuracy_score(y_binned, y_pred_rf)
print(f"Random Forest Overall Accuracy: {rf_accuracy:.2%}")

svc_pipe = Pipeline([
    ('scaler', RobustScaler()),
    ('svc', SVC(kernel='rbf', C=100, gamma=1, probability=True))
])

svc_param_grid = {
    'svc__C': [0.1, 1, 10, 100],
    'svc__gamma': [0.001, 0.01, 0.1, 1],
    'svc__kernel': ['rbf','linear']
}

# 3. Run Grid Search
svc_grid = GridSearchCV(svc_pipe, svc_param_grid, cv=kf, scoring='f1_macro', n_jobs=-1)
svc_grid.fit(X, y_binned)

print(f"Best SVC Parameters: {svc_grid.best_params_}")
print(f"Best SVC F1-Score: {svc_grid.best_score_:.3f}")

svc_pipe_final = Pipeline([

    ('scaler', RobustScaler()),
    ('svc', SVC(kernel='rbf', C=100, gamma=0.1, probability=True))
])

y_pred_svc = cross_val_predict(svc_pipe_final, X, y_binned, cv=kf)

# SVC Results
print("SVC Classification Report:")
print(classification_report(y_binned, y_pred_svc, target_names=labels))

svc_accuracy = accuracy_score(y_binned, y_pred_svc)
print(f"SVM Overall Accuracy: {svc_accuracy:.2%}")

#FIGURES

#learning curves
def plot_learning_curve(ax, estimator, title, X, y):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=kf, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)

    ax.plot(train_sizes, train_mean, 'o-', color="r", label="Training accuracy")
    ax.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation accuracy")
    ax.set_title(f"Learning Curve: {title}")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="best")
    ax.grid(True)
   
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

plot_learning_curve(axes [0],rf_grid.best_estimator_, "Random Forest", X, y_binned)
plot_learning_curve(axes [1], svc_grid.best_estimator_, "SVC", X, y_binned)

plt.tight_layout()
plt.show()

# Random Forest Heatmap
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
labels = ['Low Risk', 'Medium Risk', 'High Risk']
cm_rf = confusion_matrix(y_binned, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax[0],
            xticklabels=labels, yticklabels=labels)
ax[0].set_title('Random Forest: Thermal Risk Bins')
ax[0].set_ylabel('Actual Category')
ax[0].set_xlabel('Predicted Category')

# SVC Heatmap
cm_svc = confusion_matrix(y_binned, y_pred_svc)
sns.heatmap(cm_svc, annot=True, fmt='d', cmap='Blues', ax=ax[1],
            xticklabels=labels, yticklabels=labels)
ax[1].set_title('SVC: Thermal Risk Bins')
ax[1].set_ylabel('Actual Category')
ax[1].set_xlabel('Predicted Category')

plt.tight_layout()
plt.show()


#ROC-AUC curves
def plot_multiclass_roc(ax, y_true, y_score, model_name, colors, labels):
    
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    n_classes = 3
    
    for i, color in zip(range(n_classes), colors):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                 label=f'Class {labels[i]} (AUC = {roc_auc:0.2f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve: {model_name}')
    ax.legend(loc="lower right")


class_labels = ['Low Risk', 'Medium Risk', 'High Risk']
colors = ['navy', 'darkorange', 'darkgreen']

rf_probs = rf_grid.best_estimator_.predict_proba(X)
svc_probs = svc_grid.best_estimator_.predict_proba(X)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

plot_multiclass_roc(axes[0], y_binned, rf_probs, "Random Forest", colors, class_labels)
plot_multiclass_roc(axes[1], y_binned, svc_probs, "SVC", colors, class_labels)

plt.tight_layout()
plt.show()

#Thermal range by taxa
range = df['tmax'] - df['tmin']
plt.figure(figsize=(12, 6))
sns.lineplot(x= df['elevation'], y= range, palette='Set3')
plt.xticks(rotation=45)
plt.title('Distribution of Thermal Breadth by Taxonomic Class', fontsize=14)
plt.ylabel('Thermal Breadth (°C)')
plt.xlabel('Taxonomic Class')
plt.show()


plt.figure(figsize=(12, 6))
sns.scatterplot(x= df['lat'], y= range, palette='Set3')
plt.xticks(rotation=45)
plt.title('Distribution of Thermal Breadth by Taxonomic Class', fontsize=14)
plt.ylabel('Thermal Breadth (°C)')
plt.xlabel('Taxonomic Class')
plt.show()





# %%
