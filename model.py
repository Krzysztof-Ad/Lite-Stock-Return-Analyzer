import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, HuberRegressor
import matplotlib.pyplot as plt
import joblib

def run_model():
    #Loading data
    try:
        file_name = "data.npz"
        data_npz = np.load(file_name, allow_pickle=True)
        X = data_npz['X']
        y = data_npz['y'].ravel()
        feature_cols = data_npz['feature_cols']

        #checking shape
        if y.ndim != 1:
            y = y.ravel()

        print(f"Dataset loaded. X shape: {X.shape}, y shape: {y.shape}")
    except FileNotFoundError:
        print(f"Dataset not found in {file_name}.")
        exit()

    #Time data division
    split_point = int(len(y) * 0.8)
    X_train_val = X[:split_point]
    y_train_val = y[:split_point]
    X_test = X[split_point:]
    y_test = y[split_point:]
    print(f"Train length: {len(X_train_val)}, test length: {len(X_test)}")

    #Definition and model training
    #OLS Model
    ols_model = make_pipeline(StandardScaler(), LinearRegression())
    ols_model.fit(X_train_val, y_train_val)

    #Huber Regressor Model
    huber_model = make_pipeline(StandardScaler(), HuberRegressor(alpha=0.0001, epsilon=1.35))
    huber_model.fit(X_train_val, y_train_val)

    #SVR Model
    svr_pipeline = make_pipeline(StandardScaler(), SVR(kernel='rbf'))
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': [0.01, 0.1, 1],
        'svr__epsilon': [0.05, 0.1, 0.2]
    }
    #3 folds to make it faster
    tscv = TimeSeriesSplit(n_splits=3)
    #GridSearch
    svr_grid = GridSearchCV(
        estimator=svr_pipeline,
        param_grid=param_grid,
        scoring='neg_mean_absolute_error',
        cv=tscv,
        verbose=1,
        n_jobs=-1
    )
    print("\nStarting SVR training with help of TimeSeriesSplit...")
    svr_grid.fit(X_train_val, y_train_val)
    svr_model = svr_grid.best_estimator_
    print(f"Best SVR parameters: {svr_grid.best_params_}")

    #Calculation review for different models
    models = {
        'OLS': ols_model,
        'Huber': huber_model,
        'SVR_RBF': svr_model
    }
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        results[name] = {'MSE': mse, 'MAE': mae, 'y_pred': y_pred}
    print("\n-------RESULTS--------")
    for name, result in results.items():
        print(f"{name} model:")
        print(f"MSE: {result['MSE']:.4f}")
        print(f"MAE: {result['MAE']:.4f}")

    #SAVING MODEL AND RESULTS
    joblib.dump(svr_model, 'svr_model.pkl')
    print(f"\nBest SVR model saved to 'svr_model.pkl'")

    np.savez(
        'model_results.npz',
        y_test=y_test,
        y_pred_ols=results['OLS']['y_pred'],
        y_pred_huber=results['Huber']['y_pred'],
        y_pred_svr=results['SVR_RBF']['y_pred']
    )

    print("Test data and predictions saved to 'model_results.npz'")
    print("\n------- Model Training Completed --------")

if __name__ == "__main__":
    run_model()