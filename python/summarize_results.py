#!/usr/bin/env python3
"""
Combine and compare results from all models
"""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec


def load_all_results() -> Dict[str, Any]:
    """Load results from all model files."""
    model_types: List[str] = ['logistic', 'rf', 'svm', 'knn']
    all_results: Dict[str, Any] = {}
    
    print("Loading results from all models...\n")
    
    for model in model_types:
        file_path = Path(f"results_{model}.pkl")
        if file_path.exists():
            with open(file_path, 'rb') as f:
                all_results[model] = pickle.load(f)
            print(f"✓ Loaded: {model}")
        else:
            print(f"✗ Missing: {model}")
    
    return all_results


def create_summary_dataframe(all_results: Dict[str, Any]) -> pd.DataFrame:
    """Create summary DataFrame from all results."""
    summary_data: List[Dict[str, Any]] = []
    
    for model_type, results in all_results.items():
        summary_data.append({
            'model_type': model_type,
            'model_name': results['model_name'],
            'accuracy': results['accuracy'] * 100,
            'training_time': results['training_time']
        })
    
    df: pd.DataFrame = pd.DataFrame(summary_data)
    df = df.sort_values('accuracy', ascending=False).reset_index(drop=True)
    
    return df


def print_summary(summary_df: pd.DataFrame, all_results: Dict[str, Any]) -> Tuple[pd.Series, pd.Series]:
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("IRIS DATASET - MODEL COMPARISON SUMMARY")
    print("=" * 70 + "\n")
    
    print(summary_df.to_string(index=False))
    print()
    
    # Identify best models
    best_accuracy: pd.Series = summary_df.iloc[0]
    fastest_model: pd.Series = summary_df.loc[summary_df['training_time'].idxmin()]
    
    print(f"Best model: {best_accuracy['model_name']} "
          f"with {best_accuracy['accuracy']:.2f}% accuracy")
    print(f"Fastest model: {fastest_model['model_name']} "
          f"trained in {fastest_model['training_time']:.3f} seconds\n")
    
    return best_accuracy, fastest_model


def plot_model_comparison(summary_df: pd.DataFrame, all_results: Dict[str, Any]) -> plt.Figure:
    """Create comprehensive visualization of model comparison."""
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.facecolor'] = 'white'
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Accuracy comparison
    ax1 = fig.add_subplot(gs[0, :])
    colors = sns.color_palette("viridis", len(summary_df))
    bars = ax1.barh(summary_df['model_name'], summary_df['accuracy'], color=colors)
    ax1.set_xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlim(0, 105)
    
    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars, summary_df['accuracy'])):
        ax1.text(acc + 1, bar.get_y() + bar.get_height()/2, 
                f'{acc:.2f}%', va='center', fontsize=10, fontweight='bold')
    
    # 2. Training time comparison
    ax2 = fig.add_subplot(gs[1, 0])
    bars = ax2.bar(range(len(summary_df)), summary_df['training_time'], color=colors)
    ax2.set_xticks(range(len(summary_df)))
    ax2.set_xticklabels(summary_df['model_type'], rotation=45, ha='right')
    ax2.set_ylabel('Time (seconds)', fontsize=11, fontweight='bold')
    ax2.set_title('Training Time Comparison', fontsize=12, fontweight='bold')
    
    # Add value labels
    for bar, time in zip(bars, summary_df['training_time']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height,
                f'{time:.2f}s', ha='center', va='bottom', fontsize=9)
    
    # 3. Accuracy vs Training Time scatter
    ax3 = fig.add_subplot(gs[1, 1])
    scatter = ax3.scatter(summary_df['training_time'], summary_df['accuracy'], 
                         s=200, c=colors, alpha=0.6, edgecolors='black', linewidth=2)
    
    for _, row in summary_df.iterrows():
        ax3.annotate(row['model_type'], 
                    (row['training_time'], row['accuracy']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold')
    
    ax3.set_xlabel('Training Time (seconds)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Accuracy vs Training Time', fontsize=12, fontweight='bold')
    ax3.grid(alpha=0.3)
    
    # 4. Confusion matrices
    n_models = len(all_results)
    cm_axes = [fig.add_subplot(gs[2, i]) for i in range(2)]
    
    for idx, (model_type, results) in enumerate(all_results.items()):
        if idx >= 2:  # Only show first 2 confusion matrices
            break
        
        ax = cm_axes[idx]
        cm = results['confusion_matrix']
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', 
                   xticklabels=results['target_names'],
                   yticklabels=results['target_names'],
                   cbar_kws={'label': 'Count'},
                   ax=ax)
        
        ax.set_title(f'{results["model_name"]}\nConfusion Matrix', 
                    fontsize=11, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
    
    plt.suptitle('Iris Dataset: Comprehensive Model Comparison', 
                fontsize=16, fontweight='bold', y=0.98)
    
    return fig


def plot_confusion_matrices(all_results: Dict[str, Any]) -> plt.Figure:
    """Create detailed confusion matrix comparison."""
    n_models = len(all_results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (model_type, results) in enumerate(all_results.items()):
        ax = axes[idx]
        cm = results['confusion_matrix']
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu',
                   xticklabels=results['target_names'],
                   yticklabels=results['target_names'],
                   cbar_kws={'label': 'Count'},
                   ax=ax,
                   linewidths=1,
                   linecolor='gray')
        
        accuracy = results['accuracy'] * 100
        ax.set_title(f'{results["model_name"]}\nAccuracy: {accuracy:.2f}%',
                    fontsize=12, fontweight='bold', pad=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
    
    plt.suptitle('Confusion Matrices by Model', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    return fig


def create_detailed_metrics_table(all_results: Dict[str, Any]) -> pd.DataFrame:
    """Create detailed metrics comparison table."""
    metrics_data: List[Dict[str, Any]] = []
    
    for model_type, results in all_results.items():
        report = results['metrics']['classification_report']
        
        for class_name in results['target_names']:
            metrics_data.append({
                'model': results['model_name'],
                'class': class_name,
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1_score': report[class_name]['f1-score'],
                'support': report[class_name]['support']
            })
    
    return pd.DataFrame(metrics_data)


def generate_markdown_report(summary_df: pd.DataFrame, best_accuracy: pd.Series, fastest_model: pd.Series, all_results: Dict[str, Any]) -> str:
    """Generate markdown report."""
    report = f"""# Iris Dataset Model Comparison Report

Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary

Total models evaluated: {len(summary_df)}

### Best Performance
- **Highest Accuracy**: {best_accuracy['model_name']} ({best_accuracy['accuracy']:.2f}%)
- **Fastest Training**: {fastest_model['model_name']} ({fastest_model['training_time']:.3f}s)

## Model Rankings

"""
    
    for idx, row in summary_df.iterrows():
        report += f"{idx + 1}. **{row['model_name']}** - {row['accuracy']:.2f}% accuracy ({row['training_time']:.3f}s)\n"
    
    report += "\n## Detailed Metrics\n\n"
    
    for model_type, results in all_results.items():
        report += f"### {results['model_name']}\n\n"
        report += f"- **Accuracy**: {results['accuracy'] * 100:.2f}%\n"
        report += f"- **Training Time**: {results['training_time']:.3f}s\n\n"
        
        report_dict = results['metrics']['classification_report']
        report += "| Class | Precision | Recall | F1-Score | Support |\n"
        report += "|-------|-----------|--------|----------|----------|\n"
        
        for class_name in results['target_names']:
            class_metrics = report_dict[class_name]
            report += f"| {class_name} | {class_metrics['precision']:.3f} | "
            report += f"{class_metrics['recall']:.3f} | {class_metrics['f1-score']:.3f} | "
            report += f"{class_metrics['support']:.0f} |\n"
        
        report += "\n"
    
    report += "\n---\n*Report generated automatically by summarize_results.py*\n"
    
    return report


def main() -> None:
    """Main execution function."""
    # Load all results
    all_results = load_all_results()
    
    if not all_results:
        print("\nNo results found. Please run the models first.")
        return
    
    # Create summary
    summary_df = create_summary_dataframe(all_results)
    best_accuracy, fastest_model = print_summary(summary_df, all_results)  # type: ignore
    
    # Create visualizations
    print("Creating visualizations...")
    
    fig1 = plot_model_comparison(summary_df, all_results)
    fig1.savefig('model_comparison_comprehensive.png', dpi=300, bbox_inches='tight')
    print("✓ Comprehensive plot saved to: model_comparison_comprehensive.png")
    
    fig2 = plot_confusion_matrices(all_results)
    fig2.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("✓ Confusion matrices plot saved to: confusion_matrices.png")
    
    plt.close('all')
    
    # Create detailed metrics table
    metrics_df = create_detailed_metrics_table(all_results)
    
    # Save combined results
    combined_summary = {
        'summary': summary_df,
        'detailed_metrics': metrics_df,
        'all_results': all_results,
        'best_model': best_accuracy.to_dict(),
        'fastest_model': fastest_model.to_dict()
    }
    
    with open('combined_results.pkl', 'wb') as f:
        pickle.dump(combined_summary, f)
    print("✓ Combined results saved to: combined_results.pkl")
    
    # Generate markdown report
    report = generate_markdown_report(summary_df, best_accuracy, fastest_model, all_results)
    with open('model_comparison_report.md', 'w') as f:
        f.write(report)
    print("✓ Markdown report saved to: model_comparison_report.md")
    
    print("\nSummary complete!")


if __name__ == "__main__":
    main()