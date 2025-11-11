import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def run_analysis():
    print("--- Analysis Module ---")

    #1. LOADING DATA FROM RESULT IN NPZ FILE
    try:
        results_npz = np.load("model_results.npz", allow_pickle=True)
        y_test = results_npz["y_test"]
        y_preds = {
            'OLS': results_npz["y_pred_ols"],
            'Huber': results_npz["y_pred_huber"],
            'SVR_RBF': results_npz["y_pred_svr"]
        }
        print("Successfully loaded test data and model predictions.")
    except FileNotFoundError:
        print("ERROR! No test data or predictions saved to 'model_results.npz'.")
        exit()

    #2. MAIN PERFORMANCE PLOT
    print("\nGenerating Main Performance Plot...")

    plt.figure(figsize=(14, 6))
    plt.plot(y_test, label='Real data (target y)', color='black', alpha=0.5)
    plt.plot(y_preds['OLS'], label='OLS (prediction)', linestyle='--', alpha=0.7)
    plt.plot(y_preds['Huber'], label='Huber (prediction)', linestyle='-', alpha=0.7)
    plt.plot(y_preds['SVR_RBF'], label='SVR (prediction)', linestyle=':', alpha=0.7)
    plt.title('Model Performance: Prediction of 5 days return vs. Real data (Test Set)')
    plt.xlabel(f"Market days (in test set)")
    plt.ylabel("5-day return [%]")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.show()

    #3. ROBUSTNESS ANALYSIS
    print("\n\n----- ROBUSTNESS ANALYSIS (TOP 10 HARDEST DAYS) -----")
    print("Analyzing model performance specifically on outlier days...\n")

    #Calculating residuals
    residuals = {name: y_test - y_pred for name, y_pred in y_preds.items()}
    abs_errors = {name: np.abs(res) for name, res in residuals.items()}

    N_TOP_ERRORS = 10
    ols_abs_errors = abs_errors['OLS']
    top_error_indices = np.argsort(ols_abs_errors)[-N_TOP_ERRORS:]

    #Table preparation
    analysis_df = pd.DataFrame({
        'Y_Test (Actual Return)': y_test[top_error_indices],
        'Error_OLS': ols_abs_errors[top_error_indices],
        'Error_Huber': abs_errors['Huber'][top_error_indices],
        'Error_SVR_RBF': abs_errors['SVR_RBF'][top_error_indices]
    })
    analysis_df = analysis_df.sort_values(by='Error_OLS', ascending=False)
    print(analysis_df.to_markdown(floatfmt='.4f'))

    #Calculating mean error on these "hardest days"
    avg_error_ols = analysis_df['Error_OLS'].mean()
    avg_error_huber = analysis_df['Error_Huber'].mean()
    avg_error_svr = analysis_df['Error_SVR_RBF'].mean()

    print("\n--- Average Error on these 'Hardest Days' ---")
    print(f"  OLS (Baseline) Avg. Error:   {avg_error_ols:.4f}")
    print(f"  Huber Avg. Error:            {avg_error_huber:.4f}")
    print(f"  SVR_RBF Avg. Error:          {avg_error_svr:.4f}")

    huber_improvement = (avg_error_ols - avg_error_huber) / avg_error_ols * 100
    svr_improvement = (avg_error_ols - avg_error_svr) / avg_error_ols * 100

    print(f"\nConclusion: On outlier days, Huber reduced the average error by {huber_improvement:.2f}% vs OLS.")
    print(f"Conclusion: On outlier days, SVR_RBF reduced the average error by {svr_improvement:.2f}% vs OLS.")

    avg_errors = {'OLS': avg_error_ols, 'Huber': avg_error_huber, 'SVR_RBF': avg_error_svr}

    plt.figure(figsize=(10, 6))
    bars = plt.bar(list(avg_errors.keys()), list(avg_errors.values()), color=['#D9534F', '#5CB85C', '#0275D8'])
    plt.title('Average Absolute Error on Top 10 "Hardest" Days (Outliers)')
    plt.ylabel('Average Absolute Error (MAE)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.bar_label(bars, fmt='%.4f')
    plt.show()

    print("\n------- Robustness Analysis Completed --------")

if __name__ == "__main__":
    run_analysis()