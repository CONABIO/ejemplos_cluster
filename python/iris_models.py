#!/usr/bin/env python3
"""
Fit different classification models on iris dataset using scikit-learn
"""

import sys
import time
import argparse
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Literal
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

class ModelConfig(TypedDict):
    """Typed dictionary for model configuration."""
    name: str
    pipeline: Pipeline
    params: Optional[Dict[str, Any]]


def load_and_split_data(test_size: float = 0.3, random_state: int = 123) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Load iris dataset and create train/test split."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='species')
    
    print(f"Dataset loaded: iris with {len(X)} observations")
    print(f"Features: {', '.join(iris.feature_names)}")
    print(f"Classes: {', '.join(iris.target_names)}\n")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples\n")
    
    return X_train, X_test, y_train, y_test, iris.target_names


def get_model_pipeline(model_type: str) -> ModelConfig:
    """Get model pipeline based on type."""
    models = {
        'logistic': {
            'name': 'Logistic Regression',
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', LogisticRegression(
                    max_iter=1000,
                    random_state=123,
                    multi_class='multinomial'
                ))
            ]),
            'params': None
        },
        'rf': {
            'name': 'Random Forest',
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', RandomForestClassifier(
                    n_estimators=500,
                    random_state=123,
                    n_jobs=-1
                ))
            ]),
            'params': None
        },
        'svm': {
            'name': 'Support Vector Machine',
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', SVC(kernel='rbf', C=1.0, random_state=123))
            ]),
            'params': None
        },
        'knn': {
            'name': 'K-Nearest Neighbors',
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', KNeighborsClassifier())
            ]),
            'params': {
                'classifier__n_neighbors': [3, 5, 7, 9],
                'classifier__weights': ['uniform', 'distance']
            }
        }
    }
    
    if model_type not in models:
        raise ValueError(
            f"Unknown model type. Use: {', '.join(models.keys())}"
        )
    
    return models[model_type]


def train_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, params: Optional[Dict[str, Any]] = None) -> Pipeline:
    """Train model with optional hyperparameter tuning."""
    if params is not None:
        # Perform grid search for hyperparameter tuning
        print("Performing grid search for hyperparameter tuning...")
        grid_search = GridSearchCV(
            pipeline,
            params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=0
        )
        grid_search.fit(X_train, y_train)
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}\n")
        return grid_search.best_estimator_
    else:
        # Train model directly
        pipeline.fit(X_train, y_train)
        return pipeline


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, target_names: np.ndarray) -> Dict[str, Any]:
    """Evaluate model and return metrics."""
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Get precision, recall, f1 for each class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None
    )
    
    # Create detailed classification report
    class_report = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'support': support,
        'classification_report': class_report,
        'predictions': y_pred
    }


def print_results(model_name: str, metrics: Dict[str, Any], target_names: np.ndarray) -> None:
    """Print model evaluation results."""
    print("=" * 52)
    print(f"Model: {model_name}")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print("=" * 52)
    print()
    
    print("Confusion Matrix:")
    conf_df = pd.DataFrame(
        metrics['confusion_matrix'],
        index=[f"True {name}" for name in target_names],
        columns=[f"Pred {name}" for name in target_names]
    )
    print(conf_df)
    print()
    
    print("Per-Class Metrics:")
    metrics_df = pd.DataFrame({
        'Class': target_names,
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1-Score': metrics['f1_score'],
        'Support': metrics['support']
    })
    print(metrics_df.to_string(index=False))
    print()
    
    print("Overall Metrics:")
    report = metrics['classification_report']
    print(f"  Macro Avg - Precision: {report['macro avg']['precision']:.4f}, "
          f"Recall: {report['macro avg']['recall']:.4f}, "
          f"F1: {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted Avg - Precision: {report['weighted avg']['precision']:.4f}, "
          f"Recall: {report['weighted avg']['recall']:.4f}, "
          f"F1: {report['weighted avg']['f1-score']:.4f}")


def save_results(results: Dict[str, Any], model_type: str) -> None:
    """Save results and model to files."""
    # Save results as pickle
    results_file = f"results_{model_type}.pkl"
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to: {results_file}")
    
    # Save model
    model_file = f"model_{model_type}.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(results['model'], f)
    print(f"Model saved to: {model_file}")


def main(model_type: Literal['logistic', 'rf', 'svm', 'knn']) -> None:
    """Main execution function."""
    
    # Create logs directory if it doesn't exist
    Path("logs").mkdir(exist_ok=True)
    
    # Load data
    X_train, X_test, y_train, y_test, target_names = load_and_split_data()
    
    # Get model configuration
    model_config = get_model_pipeline(model_type)
    model_name = model_config['name']
    
    # Train model
    print(f"Training {model_name} model...")
    start_time = time.time()
    
    model = train_model(
        model_config['pipeline'],
        X_train,
        y_train,
        model_config['params']
    )
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds\n")
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, target_names)
    
    # Print results
    print_results(model_name, metrics, target_names)
    
    # Prepare results dictionary
    results = {
        'model_type': model_type,
        'model_name': model_name,
        'accuracy': metrics['accuracy'],
        'training_time': training_time,
        'confusion_matrix': metrics['confusion_matrix'],
        'metrics': metrics,
        'model': model,
        'target_names': target_names
    }
    
    # Save results
    save_results(results, model_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate a classification model on the Iris dataset."
    )
    parser.add_argument(
        "model_type",
        choices=['logistic', 'rf', 'svm', 'knn'],
        help="The type of model to train (logistic, rf, svm, knn)."
    )
    args = parser.parse_args()
    model_type = args.model_type
    main(model_type)