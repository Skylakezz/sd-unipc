# =============================================================================
#     Multi-Model Training Script
#
# Features:
# 1. Sequentially train multiple models.
# 2. Uses the 'train' directory for training.
# 3. Uses the 'test' directory for validation during training and for final testing.
# 4. Log training and validation Loss, Top-1 Acc, Precision, and Recall for each epoch.
# 5. After all tasks, consolidate all detailed history into a single CSV file.
# 6. Evaluate final performance on the independent test set and generate a summary table.
# 7. Automatically clear GPU cache.
# 8. Added L2 Regularization (Weight Decay) to the optimizer.
# 9. Added a Dropout layer before the model's classifier head.
# 10. Pre-scans and prints the total number of classes at startup.
# Date: 2025-10-10
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torchvision import datasets, models, transforms
import time
import os
import copy
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd
import random
import collections

# =============================================================================
#                             1. Global Parameter Configuration
# =============================================================================
DATA_DIR = r""
BATCH_SIZE = 128
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Regularization Parameters ---
WEIGHT_DECAY = 1e-4   # Coefficient for L2 Regularization (Weight Decay)
DROPOUT_RATE = 0.5    # Dropout layer's drop rate

MODELS_TO_TRAIN = [
    'resnet50',
    'densenet121',
    'efficientnet_b0',
    'inception_v3',
    'googlenet'
]

# =============================================================================
#                             2. Helper Function Definitions
# =============================================================================

def get_class_info(data_dir):
    
    train_dir = os.path.join(data_dir, 'train')
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"The directory '{train_dir}' does not exist. Cannot determine class information.")
    
    class_names = sorted([d.name for d in os.scandir(train_dir) if d.is_dir()])
    
    if not class_names:
        raise ValueError(f"No subdirectories found in '{train_dir}'. Check your dataset structure.")
        
    return class_names, len(class_names)



def get_dataloaders(data_dir, batch_size, image_size):
    
    print(f"    > Preparing Dataloaders with image size: {image_size}x{image_size}...")
    print(f"    > Using '{os.path.join(data_dir, 'train')}' for Training.")
    print(f"    > Using '{os.path.join(data_dir, 'test')}' for Validation & Testing.")

    resize_dim = 342 if image_size == 299 else 256

    
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize(resize_dim),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(resize_dim),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')

    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Ensure that both '{train_dir}' and '{test_dir}' exist.")

    
    image_datasets = {
        'train': datasets.ImageFolder(train_dir, data_transforms['train']),
        'val': datasets.ImageFolder(test_dir, data_transforms['val'])
    }

    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, shuffle=True, num_workers=4),
        'val': DataLoader(image_datasets['val'], batch_size=batch_size, shuffle=False, num_workers=4),
        'test': DataLoader(image_datasets['val'], batch_size=batch_size, shuffle=False, num_workers=4)
    }
    
    class_names = image_datasets['train'].classes
    
    print(f"    > Found {len(class_names)} classes.")
    print(f"    > Dataset sizes: {len(image_datasets['train'])} train images, {len(image_datasets['val'])} validation/test images.")
    
    return dataloaders, class_names


def get_model(model_name, num_classes, dropout_rate):
    """
    Creates a model based on its name and adds a Dropout layer before the classifier.
    """
    print(f"    > Creating model: {model_name} with Dropout ({dropout_rate})...")
    model = None
    if model_name == 'resnet50':
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )
    elif model_name == 'inception_v3':
        model = models.inception_v3(weights=None, init_weights=True)
        in_features_main = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features_main, num_classes)
        )
        in_features_aux = model.AuxLogits.fc.in_features
        model.AuxLogits.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features_aux, num_classes)
        )
    elif model_name == 'googlenet':
        model = models.googlenet(weights=None, init_weights=True)
        in_features_main = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features_main, num_classes)
        )
        in_features_aux1 = model.aux1.fc2.in_features
        model.aux1.fc2 = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features_aux1, num_classes)
        )
        in_features_aux2 = model.aux2.fc2.in_features
        model.aux2.fc2 = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features_aux2, num_classes)
        )
    else:
        raise ValueError(f"Model name '{model_name}' is not recognized.")
    return model


def train_model(model_name, model, dataloaders, criterion, optimizer, scheduler, num_epochs):
    """
    A unified function to train on the training set and evaluate on the validation set.
    """
    since = time.time()
    
    history = {
        'train_loss': [], 'train_top1_acc': [], 'train_precision': [], 'train_recall': [],
        'val_loss': [], 'val_top1_acc': [], 'val_precision': [], 'val_recall': []
    }

    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    saved_model_path = f'best_{model_name}_scratch.pth'

    for epoch in range(num_epochs):
        print(f'    Epoch {epoch}/{num_epochs - 1}')
        print('    ' + '-' * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train': model.train()
            else: model.eval()

            running_loss = 0.0
            all_preds = torch.tensor([], dtype=torch.long, device=DEVICE)
            all_labels = torch.tensor([], dtype=torch.long, device=DEVICE)
            dataset_size = len(dataloaders[phase].dataset)

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    if phase == 'train' and model_name in ['inception_v3', 'googlenet']:
                        if model_name == 'inception_v3':
                            outputs, aux_outputs = model(inputs)
                            loss = criterion(outputs, labels) + 0.4 * criterion(aux_outputs, labels)
                        else: # googlenet
                            outputs, aux1, aux2 = model(inputs)
                            loss = criterion(outputs, labels) + 0.3 * criterion(aux1, labels) + 0.3 * criterion(aux2, labels)
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    
                    _, preds = torch.max(outputs, 1)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                all_preds = torch.cat((all_preds, preds), dim=0)
                all_labels = torch.cat((all_labels, labels), dim=0)

            if phase == 'train': scheduler.step()

            epoch_loss = running_loss / dataset_size
            epoch_top1_acc = accuracy_score(all_labels.cpu().numpy(), all_preds.cpu().numpy())
            epoch_precision = precision_score(all_labels.cpu().numpy(), all_preds.cpu().numpy(), average='macro', zero_division=0)
            epoch_recall = recall_score(all_labels.cpu().numpy(), all_preds.cpu().numpy(), average='macro', zero_division=0)
            
            print(f'      {phase} Loss: {epoch_loss:.4f} Top-1 Acc: {epoch_top1_acc:.4f} Precision: {epoch_precision:.4f} Recall: {epoch_recall:.4f}')

            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_top1_acc'].append(epoch_top1_acc)
            history[f'{phase}_precision'].append(epoch_precision)
            history[f'{phase}_recall'].append(epoch_recall)
            
            if phase == 'val' and epoch_top1_acc > best_val_acc:
                best_val_acc = epoch_top1_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), saved_model_path)
                print(f'      > Validation accuracy increased. Saving best model to {saved_model_path}')
        print()
        
    time_elapsed = time.time() - since
    print(f'    Training for {model_name} complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'    Best val Acc for {model_name}: {best_val_acc:4f}')
    model.load_state_dict(best_model_wts)
    return model, history


def save_history_to_csv(all_models_history, filename="detailed_training_history.csv"):
    """Consolidates the detailed training history of all models and saves it to a single CSV file."""
    df = pd.DataFrame()
    for model_name, history in all_models_history.items():
        temp_df = pd.DataFrame(history)
        temp_df['epoch'] = range(1, len(temp_df) + 1)
        temp_df['model'] = model_name
        
        column_order = [
            'model', 'epoch',
            'train_loss', 'train_top1_acc', 'train_precision', 'train_recall',
            'val_loss', 'val_top1_acc', 'val_precision', 'val_recall'
        ]
        temp_df = temp_df[column_order]
        df = pd.concat([df, temp_df], ignore_index=True)
        
    try:
        df.to_csv(filename, index=False, float_format='%.4f')
        print(f"\n> Successfully saved all training history to '{filename}'")
    except Exception as e:
        print(f"\n> Error saving history to CSV: {e}")


def evaluate_on_test_set(model, dataloader):
    """Evaluates the final model's performance on the test set."""
    print(f"\n    --- Evaluating Final Best Model on Test Set ---")
    model.eval()
    all_preds = torch.tensor([], dtype=torch.long, device=DEVICE)
    all_labels = torch.tensor([], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds = torch.cat((all_preds, preds), dim=0)
            all_labels = torch.cat((all_labels, labels), dim=0)
            
    all_preds_cpu = all_preds.cpu().numpy()
    all_labels_cpu = all_labels.cpu().numpy()
    accuracy = accuracy_score(all_labels_cpu, all_preds_cpu) * 100
    precision = precision_score(all_labels_cpu, all_preds_cpu, average='macro', zero_division=0) * 100
    recall = recall_score(all_labels_cpu, all_preds_cpu, average='macro', zero_division=0) * 100
    print(f"    > Top-1 Accuracy: {accuracy:.2f}%")
    print(f"    > Macro Precision: {precision:.2f}%")
    print(f"    > Macro Recall: {recall:.2f}%\n")
    return {"Top-1 Acc. (%)": accuracy, "Precision (%)": precision, "Recall (%)": recall}

def print_summary_table(results_list):
    """Prints the final performance summary table."""
    if not results_list:
        print("No results to display.")
        return
    print("\n\n" + "=" * 80)
    print(" " * 25 + "FINAL MODEL PERFORMANCE SUMMARY")
    print("=" * 80)
    
    first_result = results_list[0]
    headers = ['Model'] + [key for key in first_result.keys() if key != 'Model']
    col_widths = {key: len(key) for key in headers}
    for result in results_list:
        for key, value in result.items():
            val_str = f"{value:.2f}" if isinstance(value, float) else str(value)
            if len(val_str) > col_widths.get(key, 0):
                col_widths[key] = len(val_str)

    header_line = "| "
    separator_line = "|-"
    for key in headers:
        header_line += f"{key:<{col_widths[key]}} | "
        separator_line += "-" * col_widths[key] + "-|-"
    print(header_line)
    print(separator_line[:-1])

    for result in results_list:
        row_line = "| "
        for key in headers:
            val = result.get(key, 'N/A')
            val_str = f"{val:.2f}" if isinstance(val, float) else str(val)
            row_line += f"{val_str:<{col_widths[key]}} | "
        print(row_line)
    print("-" * (len(header_line) - 2))


# =============================================================================
#                             3. Main Execution Flow
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  STARTING AUTOMATED MULTI-MODEL TRAINING PIPELINE (V3.0)")
    print("=" * 60)
    
    try:
        class_names_list, num_classes_total = get_class_info(DATA_DIR)
        print("\n" + "=" * 60)
        print(" " * 20 + "DATASET INFORMATION")
        print("-" * 60)
        print(f"> Data Directory: {DATA_DIR}")
        print(f"> Found {num_classes_total} classes in total.")
        if num_classes_total > 0:
            if num_classes_total <= 15:
                print(f"> Class Names: {class_names_list}")
            else:
                print(f"> First 5 Classes: {class_names_list[:5]}...")
        print("=" * 60)
    except Exception as e:
        print(f"\n[ERROR] Could not pre-scan the dataset. Please check the path and folder structure.")
        print(f"        Details: {e}")
        exit()
    
    final_results = []
    all_models_history = {} 

    for model_name in MODELS_TO_TRAIN:
        try:
            print("\n" + "=" * 60)
            print(f"      PIPELINE STEP: TRAINING MODEL - {model_name.upper()}")
            print("=" * 60)
            
            image_size = 299 if model_name == 'inception_v3' else 224
            
            dataloaders, class_names = get_dataloaders(DATA_DIR, BATCH_SIZE, image_size)
            
            if len(class_names) != num_classes_total:
                print(f"[WARNING] Mismatch in class count! Pre-scan: {num_classes_total}, Dataloader: {len(class_names)}")

            num_classes = len(class_names)
            model = get_model(model_name, num_classes, DROPOUT_RATE).to(DEVICE)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
            scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
            
            trained_model, history = train_model(model_name, model, dataloaders, criterion, optimizer, scheduler, num_epochs=NUM_EPOCHS)
            all_models_history[model_name] = history
            
            saved_model_path = f'best_{model_name}_scratch.pth'
            if os.path.exists(saved_model_path):
                best_model_for_eval = get_model(model_name, num_classes, DROPOUT_RATE).to(DEVICE)
                best_model_for_eval.load_state_dict(torch.load(saved_model_path))
                metrics = evaluate_on_test_set(best_model_for_eval, dataloaders['test'])
                metrics['Model'] = model_name.upper()
                final_results.append(metrics)
            else:
                print(f"    > WARNING: Could not find saved model at {saved_model_path}. Skipping test evaluation.")
                
        except Exception as e:
            print(f"\n\n!!!!!! An error occurred while training {model_name}: {e} !!!!!!\n\n")
            continue
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"    > Cleared CUDA cache for {model_name}.")

    save_history_to_csv(all_models_history, filename="detailed_training_history.csv")
    print_summary_table(final_results)

    print("\n" * 2 + "=" * 60)
    print("                  ALL TRAINING TASKS COMPLETED!")
    print("=" * 60)
    
    
    
    
