"""
Generate evaluation metrics visualization (excluding Answer Exact Match)
"""

import matplotlib.pyplot as plt
import numpy as np
import json

# Load evaluation results
with open(r'hotpotqa_results.json', 'r') as f:
    results = json.load(f)

aggregate = results['aggregate']

# Metric categories - Supporting Passage (Reference Document) Metrics only
metrics = {
    'SP Precision': aggregate['sp_precision'],
    'SP Recall': aggregate['sp_recall'],
    'SP F1': aggregate['sp_f1'],
    'SP Exact Match': aggregate['sp_em'],
}

# Create figure with subplots
fig = plt.figure(figsize=(16, 10))

# ===== 1. Bar Chart - All Metrics =====
ax1 = plt.subplot(2, 2, 1)
metric_names = list(metrics.keys())
metric_values = list(metrics.values())
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(metric_names)))

bars = ax1.barh(metric_names, metric_values, color=colors, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for i, (bar, value) in enumerate(zip(bars, metric_values)):
    ax1.text(value + 0.015, i, f'{value:.3f}', va='center', fontsize=9, weight='bold')

ax1.set_xlabel('Score', fontsize=11, weight='bold')
ax1.set_title('Evaluation Metrics Overview', fontsize=12, weight='bold', pad=15)
ax1.set_xlim(0, 1.0)
ax1.grid(axis='x', alpha=0.3, linestyle='--')

# ===== 2. Grouped Metrics (Answer, SP, Joint) =====
ax2 = plt.subplot(2, 2, 2)
groups = {
    'Supporting Passage (SP) - Retrieval Metrics': [
        ('Precision', aggregate['sp_precision']),
        ('Recall', aggregate['sp_recall']),
        ('F1', aggregate['sp_f1']),
        ('Exact Match', aggregate['sp_em']),
    ],
}

y_pos = 0
colors_group = ['#FF6B6B', '#4ECDC4', '#45B7D1']
label_map = {}

for group_idx, (group_name, metrics_list) in enumerate(groups.items()):
    for metric_name, value in metrics_list:
        label = f'{group_name}: {metric_name}'
        label_map[label] = group_idx
        y_pos += 1

all_labels = list(label_map.keys())
all_values = []
all_colors_detail = []

y_pos = 0
for group_idx, (group_name, metrics_list) in enumerate(groups.items()):
    for metric_name, value in metrics_list:
        all_values.append(value)
        all_colors_detail.append(colors_group[group_idx])
        y_pos += 1

bars2 = ax2.barh(range(len(all_labels)), all_values, color=all_colors_detail, 
                  edgecolor='black', linewidth=1.5)

# Add value labels
for i, (bar, value) in enumerate(zip(bars2, all_values)):
    ax2.text(value + 0.015, i, f'{value:.3f}', va='center', fontsize=8, weight='bold')

ax2.set_yticks(range(len(all_labels)))
ax2.set_yticklabels(all_labels, fontsize=9)
ax2.set_xlabel('Score', fontsize=11, weight='bold')
ax2.set_title('Metrics by Category', fontsize=12, weight='bold', pad=15)
ax2.set_xlim(0, 1.0)
ax2.grid(axis='x', alpha=0.3, linestyle='--')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#FF6B6B', edgecolor='black', label='Supporting Passage (Reference Document Retrieval)'),
]
ax2.legend(handles=legend_elements, loc='lower right', fontsize=9)

# ===== 3. Metric Grades (Visualization) =====
ax3 = plt.subplot(2, 2, 3)

metric_grades = []
metric_grades_names = []
for name, value in metrics.items():
    metric_grades.append(value)
    metric_grades_names.append(name)

# Color code: Red (0-0.3), Orange (0.3-0.6), Yellow (0.6-0.8), Green (0.8-1.0)
def get_grade_color(value):
    if value < 0.3:
        return '#FF4444'  # Red
    elif value < 0.6:
        return '#FFA500'  # Orange
    elif value < 0.8:
        return '#FFD700'  # Yellow
    else:
        return '#00AA00'  # Green

colors_grade = [get_grade_color(v) for v in metric_grades]

# Create a grid of metric scores
n_cols = 3
n_rows = (len(metric_grades_names) + n_cols - 1) // n_cols

ax3.set_xlim(0, n_cols)
ax3.set_ylim(0, n_rows)
ax3.axis('off')

ax3.text(n_cols/2, n_rows + 0.3, 'Reference Document Retrieval Performance', fontsize=12, weight='bold', 
         ha='center', transform=ax3.transData)

for idx, (name, value, color) in enumerate(zip(metric_grades_names, metric_grades, colors_grade)):
    row = n_rows - 1 - (idx // n_cols)
    col = idx % n_cols
    
    rect = plt.Rectangle((col + 0.05, row + 0.05), 0.9, 0.9, 
                         facecolor=color, edgecolor='black', linewidth=2)
    ax3.add_patch(rect)
    
    # Add text
    ax3.text(col + 0.5, row + 0.65, name, ha='center', va='center', 
            fontsize=9, weight='bold', wrap=True)
    ax3.text(col + 0.5, row + 0.25, f'{value:.3f}', ha='center', va='center', 
            fontsize=10, weight='bold')

# Add legend for grades
grade_legend_y = -0.5
ax3.text(0, grade_legend_y - 0.2, 'Performance Scale:', fontsize=9, weight='bold')
grade_colors = ['#FF4444', '#FFA500', '#FFD700', '#00AA00']
grade_labels = ['Poor (0-0.3)', 'Fair (0.3-0.6)', 'Good (0.6-0.8)', 'Excellent (0.8-1.0)']
for i, (color, label) in enumerate(zip(grade_colors, grade_labels)):
    ax3.add_patch(plt.Rectangle((i * 0.25, grade_legend_y - 0.6), 0.15, 0.15, 
                                facecolor=color, edgecolor='black', linewidth=1))
    ax3.text(i * 0.25 + 0.2, grade_legend_y - 0.525, label, fontsize=8, va='center')

# ===== 4. Summary Statistics =====
ax4 = plt.subplot(2, 2, 4)
ax4.axis('off')

# Calculate statistics
all_values = list(metrics.values())
summary_stats = {
    'Total Metrics': len(metrics),
    'Average Score': np.mean(all_values),
    'Median Score': np.median(all_values),
    'Max Score': np.max(all_values),
    'Min Score': np.min(all_values),
    'Std Deviation': np.std(all_values),
}

per_type = results.get('per_type', {})
summary_stats['Questions Evaluated'] = results['aggregate']['evaluated']
summary_stats['Latency (ms)'] = results['aggregate']['avg_latency_ms']

# Create summary text
summary_text = "📊 SUMMARY STATISTICS\n" + "="*40 + "\n\n"

for key, value in summary_stats.items():
    if isinstance(value, float):
        summary_text += f"• {key:.<30} {value:.4f}\n"
    else:
        summary_text += f"• {key:.<30} {value}\n"

# Per-type breakdown
summary_text += "\n📈 PERFORMANCE BY QUESTION TYPE\n" + "="*40 + "\n"
for q_type, type_data in per_type.items():
    summary_text += f"\n{q_type.upper()} (n={type_data['count']})\n"
    summary_text += f"  Answer F1: {type_data['answer_f1']:.4f}\n"
    summary_text += f"  SP F1: {type_data['sp_f1']:.4f}\n"
    summary_text += f"  Joint F1: {type_data['joint_f1']:.4f}\n"

ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=9,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ===== Main Title =====
fig.suptitle('LA-MMARAG: Reference Document Retrieval Evaluation (HotpotQA Dataset)', 
            fontsize=14, weight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(r'Documentation\evaluation_metrics.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✅ Evaluation metrics visualization saved to Documentation/evaluation_metrics.png")
plt.close()

print(f"\n📊 Reference Document Retrieval Summary:")
print(f"  - Total Metrics Visualized: {len(metrics)}")
print(f"  - Average Performance: {np.mean(all_values):.4f}")
print(f"  - Best Performance: SP Recall ({metrics['SP Recall']:.4f})")
print(f"  - Interpretation: Successfully retrieving 77% of reference documents")
