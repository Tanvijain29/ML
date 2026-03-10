import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use("seaborn-v0_8")

from sklearn.calibration import cross_val_predict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import KFold


from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import validation_curve

df = pd.read_csv('globtherm.csv')


#checking for outliers
#plt.plot()
#sns.boxplot(data=df[['tmin', 'tmax']])
#plt.show()
#there are outliers but they cannot be removed since they hold true biological info.

Q1 = df['tmax'].quantile(0.25)
Q3 = df['tmax'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

#print( df[(df['tmax'] < lower_bound) | (df['tmax'] > upper_bound)])
#The very small values in tmax represent marine inverts and algae that are less tolerant of heat, while a couple arthropods have extrememyl high tolerance.

Q1min = df['tmin'].quantile(0.25)
Q3min = df['tmin'].quantile(0.75)
IQRmin = Q3min - Q1min

lower_boundmin = Q1 - 1.5 * IQR
upper_boundmin = Q3 + 1.5 * IQR

#print(df[(df['tmin'] < lower_boundmin) | (df['tmin'] > upper_boundmin)])
#similarly, mammals are intolerant of cold and have high tmin values and algae and marine inverts can tolerate extreme cold. 

#Encode the categorical feature 'Taxon'
encoder = OneHotEncoder(sparse_output=False)
one_hot_encoded = encoder.fit_transform(df[['Taxon']])
one_hot_df = pd.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(['Taxon']))
df_encoded = pd.concat([df, one_hot_df], axis=1)
df_encoded = df_encoded.drop(['Taxon'], axis = 1)

#print(df_encoded.head())

#separate features and labels
X = df_encoded.drop(['tmax', 'tmin'], axis = 1)
y = df_encoded[['tmax', 'tmin']]


#trying to try a scaling+cross-validating pipeline for Random Forest
#rf_pipeline = Pipeline([
#    ('scaler', RobustScaler()),
#    ('rf', RandomForestRegressor(random_state=42))
#])

kf = KFold(n_splits=5, shuffle=True, random_state=42)#shuffling because got a low r^2 without

#grid search
#rf_param_grid = {
#    'rf__n_estimators': [200, 500, 800],
#    'rf__max_features': ['sqrt', 'log2', None]
#}

#rf_grid = GridSearchCV(rf_pipeline, rf_param_grid, cv=kf, scoring='r2', n_jobs=-1)
#rf_grid.fit(X, y)
#print(f"Best Parameters Found: {rf_grid.best_params_}")

#Validation curve - RF
#param_range = [10, 100, 200, 500, 800, 1000]

#train_scores, test_scores = validation_curve(
#    rf_pipeline, X, y, param_name="rf__n_estimators", 
#    param_range=param_range, cv=kf, scoring="r2", n_jobs=-1
#)
#train_mean = np.mean(train_scores, axis=1)
#test_mean = np.mean(test_scores, axis=1)
#plt.figure(figsize=(10, 6))
#plt.plot(param_range, train_mean, label="Training score", color="darkblue", marker='o')
#plt.plot(param_range, test_mean, label="Cross-validation score", color="darkred", marker='o')

#plt.title("Validation Curve - RF")
#plt.xlabel("Number of Trees")
#plt.ylabel("R-squared Score")
#plt.show()

#Even tho Grid Search suggested 800 trees, the validation curve shows no difference in the model after 200 trees.
# So I am going to go with the middle ground of 500 trees. 

#final_rf_model = Pipeline([
#    ('scaler', RobustScaler()),
#    ('rf', RandomForestRegressor(n_estimators=500, max_features='sqrt', random_state=42))
#])

#final_rf_model.fit(X, y)

#final_model = cross_val_score(final_rf_model, X, y, cv=kf, scoring='r2')

#print(f"Optimized R-squared (5-fold avg): {final_model.mean():.3f}")
#print(f"Individual Fold Scores: {final_model}")

#now SVM
#I am going to run the model twice once for tmax and once for tmin.
#svm_pipeline = Pipeline([
#    ('scaler', RobustScaler()),
#    ('svm', SVR(kernel='rbf'))
#])

#grid search
#svm_param_grid = {
#  'svm__C': [0.1, 1, 10, 100, 1000],
#    'svm__gamma': [1, 0.1, 0.01, 0.001, 0.0001],
#    'svm__kernel': ['linear', 'rbf']
#}

#Gridsearch Tmax
#tmax_grid = GridSearchCV(svm_pipeline, svm_param_grid, cv=kf, scoring='r2', n_jobs=-1, refit = True, verbose = 3)
#tmax_grid.fit(X, y['tmax'])
#print("tmax", tmax_grid.best_estimator_) 

#Gridsearch Tmin
#tmin_grid = GridSearchCV(svm_pipeline, svm_param_grid, cv=kf, scoring='r2', n_jobs=-1, refit = True, verbose = 3)
#tmin_grid.fit(X, y['tmin'])
#print("tmin", tmin_grid.best_params_) 


#Validation curves: tmax and tmin for C and gamma

#targets = {'Tmax': y['tmax'], 'Tmin': y['tmin']}
#params = {
#    'C': {'name': 'svm__C', 'range': [0.1, 1, 10, 100, 1000]},
#    'Gamma': {'name': 'svm__gamma', 'range': [0.0001, 0.001, 0.01, 0.1, 1]}
#}

#for t_name, t_data in targets.items():
    
    
#    for p_label, p_info in params.items():
        
        
#        if p_label == 'C':
#            pipe = Pipeline([
#                ('scaler', RobustScaler()),
#                ('svm', SVR(kernel='rbf', gamma=1))
#            ])
#       
#        else:
#           pipe = Pipeline([
 #               ('scaler', RobustScaler()),
  #              ('svm', SVR(kernel='rbf', C=100))
   #         ])

        
     #   train_scores, test_scores = validation_curve(
     #       pipe, X, t_data, param_name=p_info['name'], 
     #       param_range=p_info['range'], cv=kf, scoring="r2", n_jobs=-1
     #   )


#        plt.figure(figsize=(10, 5))
#        plt.semilogx(p_info['range'], np.mean(train_scores, axis=1), 
#                     label="Training score", color="navy", marker='o')
#        plt.semilogx(p_info['range'], np.mean(test_scores, axis=1), 
#                     label="Cross-validation score", color="darkred", marker='o')
#        plt.ylim(0, 1.1) 
        
#        plt.title(f"SVM Validation Curve: {p_label} Sensitivity for {t_name}", fontsize=13)
#        plt.xlabel(f"{p_label} Value (Log Scale)")
#        plt.ylabel("R-squared Score")
#        plt.legend(loc="best")
#        plt.grid(True, which="both", ls="-", alpha=0.2)
#        plt.show()


#final model

#svm_final_pipeline = Pipeline([
#    ('scaler', RobustScaler()),
#    ('svm', SVR(kernel='rbf', C= 100, gamma = 1))
#])

#svm_final_pipeline.fit(X, y['tmax'])
#svm_final_pipeline.fit(X, y['tmin'])

#tmax_final_model = cross_val_score(svm_final_pipeline,X, y['tmax'], cv = kf, scoring = 'r2' )
#tmin_final_model = cross_val_score(svm_final_pipeline,X, y['tmin'], cv = kf, scoring = 'r2' )


#print(f"Final Tmax R2: {tmax_final_model.mean():.3f}")
#print(f"Final Tmin R2: {tmin_final_model.mean():.3f}")

##Figures

#Actual vs Predicted 
#rf_preds_all = cross_val_predict(final_rf_model, X, y, cv=kf)

#rf_pred_tmax = rf_preds_all[:, 0]
#rf_pred_tmin = rf_preds_all[:, 1]


#def plot_regression_results(y_true, y_pred, title, color):
#    plt.figure(figsize=(8, 6))
#    sns.scatterplot(x=y_true, y=y_pred, alpha=0.5, color=color)
#    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
#    plt.title(title, fontsize=14)
#    plt.xlabel('Actual Temperature (°C)')
#    plt.ylabel('Predicted Temperature (°C)')
#    plt.grid(True, alpha=0.3)
#    plt.show()

#plot_regression_results(y['tmax'].values.ravel(), rf_pred_tmax, "RF: Actual vs Predicted Tmax", "darkgreen")
#plot_regression_results(y['tmin'].values.ravel(), rf_pred_tmin, "RF: Actual vs Predicted Tmin", "darkblue")


#svm_pred_tmax = cross_val_predict(svm_final_pipeline, X, y['tmax'].values.ravel(), cv=kf)
#svm_pred_tmin = cross_val_predict(svm_final_pipeline, X, y['tmin'].values.ravel(), cv=kf)


#plot_regression_results(y['tmax'].values.ravel(), svm_pred_tmax, "SVM: Actual vs Predicted Tmax", "orange")
#plot_regression_results(y['tmin'].values.ravel(), svm_pred_tmin, "SVM: Actual vs Predicted Tmin", "red")


#feature importance
#importances = final_rf_model.named_steps['rf'].feature_importances_
#feature_names = X.columns

#rf_feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
#rf_feat_df = rf_feat_df.sort_values(by='Importance', ascending=False).head(10)

#plt.figure(figsize=(10, 6))
#sns.barplot(x='Importance', y='Feature', data=rf_feat_df, palette='viridis')
#plt.title('Top Drivers of Global Thermal Limits (Random Forest)', fontsize=14)
#plt.xlabel('Mean Decrease in Impurity')
#plt.show()

#residual plots
#def plot_residuals_manual(y_true, y_pred, title, color):
#    # Calculate residuals manually
#    residuals = y_true - y_pred
    
#    plt.figure(figsize=(10, 5))
    
    # Create the scatter plot
#    sns.scatterplot(x=y_pred, y=residuals, alpha=0.4, color=color)
    
    # Add the horizontal line at zero
#    plt.axhline(y=0, color='red', linestyle='--', lw=2)
    
#    plt.title(f"Residual Plot: {title}", fontsize=14)
#    plt.xlabel("Predicted Temperature (°C)")
#    plt.ylabel("Residuals (Actual - Predicted)")
#    plt.grid(True, alpha=0.3)
 #   plt.show()

# Run for Random Forest (Multi-output)
#plot_residuals_manual(y['tmax'].values.ravel(), rf_pred_tmax, "RF Tmax", "darkgreen")
#plot_residuals_manual(y['tmin'].values.ravel(), rf_pred_tmin, "RF Tmin", "darkblue")

# Run for SVM (Separate)
#plot_residuals_manual(y['tmax'].values.ravel(), svm_pred_tmax, "SVM Tmax", "orange")
#plot_residuals_manual(y['tmin'].values.ravel(), svm_pred_tmin, "SVM Tmin", "red")