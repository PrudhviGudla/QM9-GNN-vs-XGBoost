import mlflow
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_mlflow_results(experiment_name="QM9_Benchmark_Final"):
    """
    Fetches all runs from MLflow and returns them as a pandas DataFrame.
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"Experiment '{experiment_name}' not found!")
        return None

    df = mlflow.search_runs([experiment.experiment_id])
    # Clean up columns (remove 'params.', 'metrics.' prefixes for easier access)
    df.columns = [c.replace('params.', '').replace('metrics.', '') for c in df.columns]

    return df

def plot_model_comparison(target_index=0, experiment_name="QM9_Benchmark_Final"):
    """
    Plots a bar chart comparing the Final Test R2 of all models for a specific target.
    """
    df = get_mlflow_results(experiment_name)
    if df is None: return

    # Filter for the specific target
    target_df = df[df['target_index'].astype(str) == str(target_index)].copy()

    if target_df.empty:
        print(f"No runs found for Target {target_index}")
        return

    # Sort by R2 score descending
    target_df = target_df.sort_values(by='test_r2', ascending=False)

    # Normalize the run name column for plotting
    # (Handles cases where it might be 'tags.mlflow.runName' or just 'run_name')
    if 'tags.mlflow.runName' in target_df.columns:
        x_col = 'tags.mlflow.runName'
    elif 'run_name' in target_df.columns:
        x_col = 'run_name'
    else:
        # Fallback: create a name from index if neither exists
        target_df['run_name'] = target_df.index
        x_col = 'run_name'

    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=target_df, x=x_col, y='test_r2', palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.title(f"Model Comparison - Target {target_index} (Test R2)")
    plt.ylabel("R2 Score")
    plt.ylim(0, 1) 
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def plot_learning_curves(target_index=0, experiment_name="QM9_Benchmark_Final"):
    """
    Reconstructs training curves from MLflow history for GNN models.
    """
    client = mlflow.tracking.MlflowClient()
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None: return

    # Get runs for this target
    runs = mlflow.search_runs([experiment.experiment_id])
    target_runs = runs[runs['params.target_index'].astype(str) == str(target_index)]

    plt.figure(figsize=(12, 6))

    for _, run in target_runs.iterrows():
        run_id = run.run_id
        # robustly get run name
        run_name = run.get('tags.mlflow.runName', run.get('run_name', run_id))

        if "XGBoost" in str(run_name):
            continue

        # Fetch metric history
        try:
            history = client.get_metric_history(run_id, "val_r2")

            # --- FIX: SORT BY STEP ---
            # 1. Create pairs of (step, value)
            data_points = [(m.step, m.value) for m in history]

            # 2. Sort the pairs based on the step (index 0)
            data_points.sort(key=lambda x: x[0])

            # 3. Unpack them back into lists for plotting
            if not data_points:
                continue

            steps = [x[0] for x in data_points]
            values = [x[1] for x in data_points]
            # -------------------------

            plt.plot(steps, values, label=run_name)
        except Exception as e:
            print(f"Skipping {run_name}: {e}")
            continue

    plt.title(f"Validation R2 Curves - Target {target_index}")
    plt.xlabel("Epochs")
    plt.ylabel("Validation R2")
    plt.legend()
    plt.grid(True)
    plt.show()
