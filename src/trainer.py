import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import os
import copy

class EarlyStopping:
    """Stops training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def plot_metrics(history, save_path="training_plots.png", model_name="Model"):
    """Generates 3 subplots: Loss, MAE, and R2."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'{model_name} Training Metrics', fontsize=16)

    # Plot 1: MSE Loss
    axs[0].plot(epochs, history['train_loss'], label='Train Loss')
    axs[0].plot(epochs, history['val_loss'], label='Val Loss')
    axs[0].set_title('MSE Loss')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Loss (MSE)')
    axs[0].legend()

    # Plot 2: MAE
    axs[1].plot(epochs, history['train_mae'], label='Train MAE')
    axs[1].plot(epochs, history['val_mae'], label='Val MAE')
    axs[1].set_title('Mean Absolute Error')
    axs[1].set_xlabel('Epochs')
    axs[1].legend()

    # Plot 3: R2 Score
    axs[2].plot(epochs, history['train_r2'], label='Train R2')
    axs[2].plot(epochs, history['val_r2'], label='Val R2')
    axs[2].set_title('R2 Score')
    axs[2].set_xlabel('Epochs')
    axs[2].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def train_gnn_experiment(model, device, loaders, config, experiment_name="QM9_Experiment", run_name = None, target_index=0, plot_dir="./result_plots"):

    os.makedirs(plot_dir, exist_ok=True)

    mlflow.set_experiment(experiment_name)
    if run_name is None:
        run_name = model.__class__.__name__

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(config)
        mlflow.log_param("model_type", model.__class__.__name__)
        mlflow.log_param("target_index", target_index)
        mlflow.log_param("device", device)

        model = model.to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get('lr', 0.001),
            weight_decay=config.get('weight_decay', 1e-4)
        )

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.get('scheduler_factor', 0.7),
            patience=config.get('scheduler_patience', 10),
            min_lr=config.get('min_lr', 1e-6)
        )

        stopper = EarlyStopping(patience=config.get('patience', 20))
        criterion = torch.nn.MSELoss()

        history = {k: [] for k in ['train_loss', 'val_loss', 'train_mae', 'val_mae', 'train_r2', 'val_r2']}

        best_model_wts = copy.deepcopy(model.state_dict())
        best_val_loss = float('inf')

        print(f"Starting training for {run_name} on target index {target_index}...")

        for epoch in range(config['epochs']):
            model.train()
            train_loss_accum = 0
            all_preds, all_targets = [], []

            for batch in loaders['train']:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch)
                target = batch.y[:, target_index].view(-1, 1)

                loss = criterion(out, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss_accum += loss.item()
                all_preds.append(out.detach().cpu())
                all_targets.append(target.detach().cpu())

            # Metrics Calculation
            train_preds = torch.cat(all_preds).numpy()
            train_targs = torch.cat(all_targets).numpy()
            avg_train_loss = train_loss_accum / len(loaders['train'])
            train_r2 = r2_score(train_targs, train_preds)
            train_mae = mean_absolute_error(train_targs, train_preds)

            # Validation
            val_metrics = evaluate_gnn(model, loaders['val'], device, criterion, target_index)

            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                best_model_wts = copy.deepcopy(model.state_dict())
                print(f"  * New Best Model (Loss: {best_val_loss:.4f})")

            # Logging
            scheduler.step(val_metrics['loss'])

            history['train_loss'].append(avg_train_loss)
            history['train_mae'].append(train_mae)
            history['train_r2'].append(train_r2)
            history['val_loss'].append(val_metrics['loss'])
            history['val_mae'].append(val_metrics['mae'])
            history['val_r2'].append(val_metrics['r2'])

            mlflow.log_metrics({
                "train_loss": avg_train_loss, "val_loss": val_metrics['loss'],
                "train_r2": train_r2, "val_r2": val_metrics['r2']
            }, step=epoch)

            print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val R2: {val_metrics['r2']:.4f}")

            stopper(val_metrics['loss'])
            if stopper.early_stop:
                print("Early stopping triggered.")
                break

        print(f"Restoring best model weights with Val Loss: {best_val_loss:.4f}")
        model.load_state_dict(best_model_wts)

        # Final Test
        test_metrics = evaluate_gnn(model, loaders['test'], device, criterion, target_index)
        print(f"Final Test R2: {test_metrics['r2']:.4f}")
        mlflow.log_metrics({"test_loss": test_metrics['loss'], "test_r2": test_metrics['r2'], "test_mae": test_metrics['mae']})

        # Artifacts
        mlflow.pytorch.log_model(model, artifact_path="model")
        plot_path = f"{plot_dir}/{run_name}_plots.png"
        plot_metrics(history, save_path=plot_path, model_name=model.__class__.__name__)
        mlflow.log_artifact(plot_path)
        # if os.path.exists(plot_path): os.remove(plot_path)

    return history

def evaluate_gnn(model, loader, device, criterion, target_index=0):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            target = batch.y[:, target_index].view(-1, 1)
            loss = criterion(out, target)
            total_loss += loss.item()
            all_preds.append(out.cpu())
            all_targets.append(target.cpu())
    preds = torch.cat(all_preds).numpy()
    targs = torch.cat(all_targets).numpy()
    return {
        'loss': total_loss / len(loader),
        'mae': mean_absolute_error(targs, preds),
        'r2': r2_score(targs, preds)
    }

def train_xgboost_experiment(data, device, config, experiment_name="GNN_Experiment", run_name = None, target_index=0, plot_dir="./result_plots"):

    os.makedirs(plot_dir, exist_ok=True)
    mlflow.set_experiment(experiment_name)

    xgb_device = "cuda" if "cuda" in str(device) else "cpu"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(config)
        mlflow.log_param("target_index", target_index)
        mlflow.log_param("device", xgb_device)

        # Load Data
        X_train, y_train_full = data[0]
        X_val, y_val_full = data[1]
        X_test, y_test_full = data[2]

        y_train = y_train_full[:, target_index]
        y_val = y_val_full[:, target_index]
        y_test = y_test_full[:, target_index]

        print(f"Training XGBoost on features shape: {X_train.shape}")

        # Model
        model = xgb.XGBRegressor(
            n_estimators=config.get('n_estimators', 2000),
            learning_rate=config.get('learning_rate', 0.05),
            max_depth=config.get('max_depth', 8),
            subsample=config.get('subsample', 0.8),
            colsample_bytree=config.get('colsample_bytree', 0.8),
            early_stopping_rounds=config.get('patience', 50),
            tree_method='hist',
            device=xgb_device,
            eval_metric="rmse",
            n_jobs=-1
        )

        # Fit
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=100
        )

        if hasattr(model, 'best_iteration'):
             print(f"XGBoost Best Iteration: {model.best_iteration} (Best Score: {model.best_score:.4f})")

        # Evaluate
        preds_train = model.predict(X_train)
        preds_val = model.predict(X_val)
        preds_test = model.predict(X_test)

        metrics = {
            "train_r2": r2_score(y_train, preds_train),
            "val_r2": r2_score(y_val, preds_val),
            "test_r2": r2_score(y_test, preds_test),
            "test_mae": mean_absolute_error(y_test, preds_test),
            "test_rmse": np.sqrt(mean_squared_error(y_test, preds_test))
        }

        print(f"XGBoost Final Test R2: {metrics['test_r2']:.4f}")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="xgboost_model")

        # Plot Learning Curves
        results = model.evals_result()
        epochs = len(results['validation_0']['rmse'])
        x_axis = range(0, epochs)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x_axis, results['validation_0']['rmse'], label='Train RMSE')
        ax.plot(x_axis, results['validation_1']['rmse'], label='Val RMSE')

        if hasattr(model, 'best_iteration'):
             ax.axvline(x=model.best_iteration, color='green', linestyle='--', label='Best Iteration')

        ax.legend()
        plt.title('XGBoost Loss')
        plt.xlabel('Boosting Rounds')
        plt.ylabel('RMSE')

        plot_path = f"{plot_dir}/{run_name}_plots.png"
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)
        # if os.path.exists(plot_path): os.remove(plot_path)
