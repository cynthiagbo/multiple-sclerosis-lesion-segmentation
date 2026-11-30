import os
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from monai.transforms import *
from monai.data import Dataset, DataLoader
from monai.losses import DiceCELoss, TverskyLoss, DiceFocalLoss, GeneralizedDiceLoss
from monai.metrics import DiceMetric
from preprocessing import get_train_transforms, get_val_transforms
from preprocessing import preprocess_all
from models import *
from sklearn.model_selection import train_test_split
from monai.networks.utils import one_hot
from monai.inferers import sliding_window_inference
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler


def cargar_datos(base_dir):
    if not os.path.exists(base_dir) or len(os.listdir(base_dir)) == 0:
        preprocess_all(root_dir="C:/TFG/imagenes", output_dir=base_dir)

    dic = []
    for paciente in sorted(os.listdir(base_dir)):
        paciente_path = os.path.join(base_dir, paciente)
        for tiempo in sorted(os.listdir(paciente_path)):
            tiempo_path = os.path.join(paciente_path, tiempo)
            
            archivos = os.listdir(tiempo_path)

            t1_nombre = "t1_final.nii.gz"
            t2_nombre = "t2_final.nii.gz"
            flair_nombre = "flair_final.nii.gz"
            mask_nombre = "mask_resampled.nii.gz"

            t1 = os.path.join(tiempo_path, t1_nombre) if t1_nombre in archivos else None
            t2 = os.path.join(tiempo_path, t2_nombre) if t2_nombre in archivos else None
            flair = os.path.join(tiempo_path, flair_nombre) if flair_nombre in archivos else None
            mask = os.path.join(tiempo_path, mask_nombre) if mask_nombre in archivos else None

            if all([t1, t2, flair, mask]):
                dic.append({"image": [t1, t2, flair], "label": mask})
            else:
                print(f"Saltando {tiempo_path}:")
                if not t1: print("Falta T1")
                if not t2: print("Falta T2")
                if not flair: print("Falta FLAIR")
                if not mask: print("Falta MASK")

    print(f"Total muestras encontradas: {len(dic)}")

    #separa 30% para validación y test
    train_files, val_test_files = train_test_split(dic, test_size=0.3, random_state=42)
    #divide validación y test en dos partes iguales (15% validación, 15% test)
    val_files, test_files = train_test_split(val_test_files, test_size=0.5, random_state=42)

    print(f"Entrenamiento: {len(train_files)} muestras")
    print(f"Validación: {len(val_files)} muestras")
    print(f"Test: {len(test_files)} muestras")

    return train_files, val_files, test_files


def entrenar_modelo(model, train_loader, val_loader, loss_function, optimizer, scheduler, dice_metric, model_path, device, trial=None, epochs=200, patience=20):
    best_dice = -1.0
    counter = 0
    loss_values, dice_values = [], []

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}")
        model.train()
        epoch_loss = 0
        for batch_data in train_loader:
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        loss_values.append(avg_loss)
        print(f"Loss: {avg_loss:.4f}")

        model.eval()
        with torch.no_grad():
            dice_metric.reset()

            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)

                val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 1, model)
                val_outputs = torch.argmax(val_outputs, dim=1, keepdim=True)
                val_outputs = one_hot(val_outputs, num_classes=2)
                val_labels = one_hot(val_labels, num_classes=2)

                dice_metric(y_pred=val_outputs, y=val_labels)

            dice_score = dice_metric.aggregate()[0].item()
            dice_values.append(dice_score)
            print(f"Validation Dice: {dice_score:.4f}")

            scheduler.step(dice_score)

            #Pruning
            if trial is not None:
                trial.report(dice_score, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            if dice_score > best_dice:
                best_dice = max(best_dice, dice_score)
                torch.save(model.state_dict(), model_path)
                print("Nuevo mejor modelo guardado.")
                counter = 0
            else:
                counter += 1
                print(f"No mejora en validación. Contador: {counter}/{patience}")
                if counter >= patience:
                    print(f"Early stopping. No hubo mejora en {patience} épocas.")
                    break

    return loss_values, dice_values, best_dice

def evaluar_modelo(model, test_loader, dice_metric, model_path, device):
    print("\nEvaluación final en el conjunto de test")
    model.load_state_dict(torch.load(model_path))
    model.eval()
    dice_metric.reset()

    dice_scores = []

    with torch.no_grad():
        for test_data in test_loader:
            test_inputs = test_data["image"].to(device)
            test_labels = test_data["label"].to(device)

            test_outputs = sliding_window_inference(test_inputs, (96, 96, 96), 1, model)
            test_outputs = torch.argmax(test_outputs, dim=1, keepdim=True)
            test_outputs = one_hot(test_outputs, num_classes=2)
            test_labels = one_hot(test_labels, num_classes=2)

            dice_metric.reset()

            dice_metric(y_pred=test_outputs, y=test_labels)

            dice_val = dice_metric.aggregate()[0].item()

            dice_scores.append(dice_val)

    dice_mean = np.mean(dice_scores)
    dice_std = np.std(dice_scores)

    print(f"Dice en test: {dice_mean:.4f} ± {dice_std:.4f}")


def objective(trial):
    #Hiperparámetros sugeridos por Optuna
    lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-3, log=True)
    #loss_name = trial.suggest_categorical("loss_fn", ["DiceCELoss", "DiceFocalLoss"])

    #Datos
    base_dir = "C:/TFG/preprocesado"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_files, val_files, _ = cargar_datos(base_dir)

    train_ds = Dataset(data=train_files, transform=get_train_transforms())
    val_ds = Dataset(data=val_files, transform=get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)

    #Modelo
    model = get_swinunetr_model().to(device)

    #Optimizador
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    #Scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5)

    '''
    #Función de perdida
    if loss_name == "DiceCELoss":
        loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    elif loss_name == "DiceFocalLoss":
        loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, lambda_dice=1.5, lambda_focal=0.5)
    '''
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)

    #Métrica
    dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=True)

    #Entrenar
    model_path = "temp_model.pth"
    _, _, best_dice = entrenar_modelo(model, train_loader, val_loader, loss_function, optimizer, scheduler, dice_metric, model_path, device, trial=trial, epochs=40, patience=10)

    return best_dice


def plot_training_curves(loss_values, dice_values, model_path):
    plt.figure("Entrenamiento", figsize=(12, 5))

    #Gráfica loss
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(loss_values) + 1), loss_values, marker='o')
    plt.title("Loss por Época")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.grid(True)

    #Gráfica dice
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(dice_values) + 1), dice_values, marker='o', color='green')
    plt.title("Dice de Validación por Época")
    plt.xlabel("Época")
    plt.ylabel("Dice")
    plt.grid(True)

    plt.tight_layout()

    model_name = os.path.splitext(os.path.basename(model_path))[0]
    output_path = os.path.join(os.path.dirname(model_path), model_name + ".png")

    plt.savefig(output_path)
    plt.close()

'''
############### ESTA PARTE DEL CÓDIGO SE UTILIZÓ PARA PRUEBAS MANUALES ###############

def main():
    
    base_dir = "C:/TFG/preprocesado"
    model_dir = "C:/TFG/model"
    os.makedirs(model_dir, exist_ok=True)

    #comprueba si hay una GPU compatible con CUDA sino se ejecuta en CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    train_files, val_files, test_files = cargar_datos(base_dir)

    train_ds = Dataset(data=train_files, transform=get_train_transforms())
    val_ds = Dataset(data=val_files, transform=get_val_transforms())
    test_ds = Dataset(data=test_files, transform=get_val_transforms())

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)
    test_loader = DataLoader(test_ds, batch_size=1)
    
    #model = get_effivitcaps3d_model().to(device)
    model = get_swinunetr_model().to(device)
    #model = get_segformer_model().to(device)

    #Optimizador
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    #Scheduler
    scheduler = ReduceLROnPlateau(optimizer, mode='max')

    #Función de perdida
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)

    #loss_function = TverskyLoss(to_onehot_y=True, softmax=True, alpha=0.3, beta=0.7)

    #loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, lambda_dice=0.5, lambda_focal=1.5)

    #loss_function = GeneralizedDiceLoss(to_onehot_y=True, softmax=True)

    dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=True)

    model_path = os.path.join(model_dir, "swinunetr_augmentations_mas.pth")
    loss_values, dice_values, _ = entrenar_modelo(model, train_loader, val_loader, loss_function, optimizer, scheduler, dice_metric, model_path, device)
    plot_training_curves(loss_values, dice_values, model_path)
    evaluar_modelo(model, test_loader, dice_metric, model_path, device)

if __name__ == "__main__":
    main()

############### FIN DE LA PARTE DE PRUEBAS MANUALES ###############

'''

def main():
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=pruner
    )
    study.optimize(objective, n_trials=100, timeout=36000)

    n_trials = len(study.trials)
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    print(f"Total de trials: {n_trials}")
    print(f"Trials completados: {len(completed_trials)}")
    print(f"Trials podados (pruned): {len(pruned_trials)}")

    for trial in study.trials:
        print(f"Trial {trial.number}:")
        print(f"  Params: {trial.params}")
        print(f"  Dice: {trial.value}\n")

    print(f"Mejores hiperparámetros: {study.best_params}\n")

    #Entrenar el modelo con los mejores parámetros
    mejores_param = study.best_params

    lr = mejores_param["lr"]
    weight_decay = mejores_param["weight_decay"]
    #loss_name = mejores_param["loss_fn"]

    base_dir = "C:/TFG/preprocesado"
    model_dir = "C:/TFG/model"
    os.makedirs(model_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_files, val_files, test_files = cargar_datos(base_dir)
    train_ds = Dataset(data=train_files, transform=get_train_transforms())
    val_ds = Dataset(data=val_files, transform=get_val_transforms())
    test_ds = Dataset(data=test_files, transform=get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1)
    test_loader = DataLoader(test_ds, batch_size=1)

    model = get_swinunetr_model().to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max')

    '''
    if loss_name == "DiceCELoss":
        loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    elif loss_name == "DiceFocalLoss":
        loss_function = DiceFocalLoss(to_onehot_y=True, softmax=True, lambda_dice=1.5, lambda_focal=0.5)
    '''

    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=True)

    model_path = os.path.join(model_dir, "swinunetr_optuna2.pth")
    loss_values, dice_values, _ = entrenar_modelo(model, train_loader, val_loader, loss_function, optimizer, scheduler, dice_metric, model_path, device)
    plot_training_curves(loss_values, dice_values, model_path)
    evaluar_modelo(model, test_loader, dice_metric, model_path, device)

if __name__ == "__main__":
    main()