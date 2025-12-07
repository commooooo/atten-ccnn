"""
Training logic for SSVEP-CNN models.

This module provides:
- Training loop with validation
- Subject-independent training (leave-one-subject-out)
- Subject-dependent training (k-fold cross-validation)
- Learning rate scheduling and early stopping
- Training history logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import numpy as np
from tqdm import tqdm
import time
import copy


class Trainer:
    """
    Trainer for SSVEP classification models.
    
    Handles training loop, validation, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 0.001,
        momentum: float = 0.9,
        weight_decay: float = 0.001,
        num_epochs: int = 120,
        patience: int = 20
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            device: Device to train on (cuda/cpu)
            learning_rate: Initial learning rate
            momentum: SGD momentum
            weight_decay: L2 regularization weight
            num_epochs: Maximum training epochs
            patience: Early stopping patience (default: 20)
        """
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer (SGD with momentum as per paper)
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epoch_time': []
        }
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            (average_loss, accuracy)
        """
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for features, labels in train_loader:
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * features.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader, return_predictions: bool = False):
        """
        Validate model on validation set.

        Args:
            val_loader: Validation data loader
            return_predictions: If True, return detailed evaluation dict

        Returns:
            If return_predictions=False: (avg_loss, accuracy)
            If return_predictions=True: dict with loss, accuracy, predictions, labels, probs
        """
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        all_predictions = []
        all_labels = []
        all_probs = []

        for features, labels in val_loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            outputs = self.model(features)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * features.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if return_predictions:
                all_predictions.append(predicted.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                all_probs.append(probs.cpu().numpy())

        avg_loss = total_loss / total
        accuracy = correct / total

        if return_predictions:
            return {
                'loss': avg_loss,
                'accuracy': accuracy,
                'predictions': np.concatenate(all_predictions),
                'labels': np.concatenate(all_labels),
                'probabilities': np.concatenate(all_probs)
            }
        else:
            return avg_loss, accuracy
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Full training loop with early stopping.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            verbose: Whether to print progress

        Returns:
            Training history dictionary
        """
        best_val_acc = 0.0
        best_model_state = None
        best_epoch = 0
        patience_counter = 0

        iterator = range(self.num_epochs)
        if verbose:
            iterator = tqdm(iterator, desc="Training", unit="epoch")

        for epoch in iterator:
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # Validate
            if val_loader is not None:
                val_loss, val_acc = self.validate(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)

                # Save best model and check early stopping
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    best_epoch = epoch
                    patience_counter = 0  # Reset patience
                else:
                    patience_counter += 1

                # Early stopping
                if patience_counter >= self.patience:
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch+1}. Best epoch: {best_epoch+1}, Best val acc: {best_val_acc:.4f}")
                    break

            epoch_time = time.time() - start_time
            self.history['epoch_time'].append(epoch_time)

            # Update progress bar
            if verbose and isinstance(iterator, tqdm):
                if val_loader is not None:
                    iterator.set_postfix({
                        'train_acc': f'{train_acc:.3f}',
                        'val_acc': f'{val_acc:.3f}',
                        'patience': f'{patience_counter}/{self.patience}'
                    })
                else:
                    iterator.set_postfix({'train_acc': f'{train_acc:.3f}'})

        # Restore best model if validation was used
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            if verbose:
                print(f"Restored best model from epoch {best_epoch+1}")

        return self.history
    
    def get_predictions(
        self, 
        data_loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get model predictions on a dataset.
        
        Args:
            data_loader: Data loader
            
        Returns:
            (predictions, true_labels, probabilities)
        """
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for features, labels in data_loader:
                features = features.to(self.device)
                
                outputs = self.model(features)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.append(predicted.cpu().numpy())
                all_labels.append(labels.numpy())
                all_probs.append(probs.cpu().numpy())
        
        predictions = np.concatenate(all_preds)
        true_labels = np.concatenate(all_labels)
        probabilities = np.concatenate(all_probs)
        
        return predictions, true_labels, probabilities


if __name__ == "__main__":
   pass