import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style='whitegrid')
plt.rcParams.update({'font.size': 12})

# Ensure output directories exist
os.makedirs('reports/eda', exist_ok=True)

print('--- Phase 1: Loading 40,000-Row Nuclear Telemetry Dataset ---')
df = pd.read_csv('data/raw/nuclear_sensors_40k.csv')

# 1. Summary Statistics & Metrics Export
stats_summary = {
    'total_rows': int(df.shape[0]),
    'total_features': int(df.shape[1] - 1),
    'class_distribution': {
        'Normal_0': int((df['target_status'] == 0).sum()),
        'Warning_1': int((df['target_status'] == 1).sum()),
        'Critical_2': int((df['target_status'] == 2).sum())
    },
    'missing_values': int(df.isnull().sum().sum()),
    'feature_means': df.drop(columns=['target_status']).mean().round(2).to_dict()
}

with open('reports/eda/eda_summary_metrics.json', 'w') as f:
    json.dump(stats_summary, f, indent=4)
print('Saved statistical metrics to reports/eda/eda_summary_metrics.json')

# 2. Plot 1: Target Class Distribution Bar Chart
plt.figure(figsize=(8, 5))
ax = sns.countplot(x='target_status', data=df, palette=['#2ecc71', '#f39c12', '#e74c3c'])
plt.title('Nuclear Reactor State Distribution (40,000 Readings)', fontsize=14, fontweight='bold')
plt.xlabel('Reactor Status (0: Normal | 1: Warning | 2: Critical)')
plt.ylabel('Sensor Record Count')
plt.xticks([0, 1, 2], ['Normal (0)', 'Warning (1)', 'Critical (2)'])

for p in ax.patches:
    ax.annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center', xytext=(0, 8), textcoords='offset points', fontweight='bold')

plt.tight_layout()
plt.savefig('reports/eda/01_target_class_distribution.png', dpi=300)
plt.close()
print('Saved plot: reports/eda/01_target_class_distribution.png')

# 3. Plot 2: Correlation Heatmap
plt.figure(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', mask=mask, vmin=-1, vmax=1, linewidths=0.5)
plt.title('Sensor Telemetry Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/eda/02_correlation_heatmap.png', dpi=300)
plt.close()
print('Saved plot: reports/eda/02_correlation_heatmap.png')

# 4. Plot 3: Feature Distributions by Reactor Status
features = ['core_temperature', 'coolant_pressure', 'coolant_flow_rate', 'radiation_level']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

colors = ['#2ecc71', '#f39c12', '#e74c3c']
labels = ['Normal', 'Warning', 'Critical']

for i, feature in enumerate(features):
    clean_title = feature.replace('_', ' ').title()
    for status_val in [0, 1, 2]:
        sns.kdeplot(
            data=df[df['target_status'] == status_val][feature],
            ax=axes[i],
            label=labels[status_val],
            color=colors[status_val],
            fill=True,
            alpha=0.3
        )
    axes[i].set_title(f'Distribution: {clean_title}', fontweight='bold')
    axes[i].legend()

plt.suptitle('Sensor Feature Profiles Across Disaster States', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/eda/03_feature_distributions.png', dpi=300)
plt.close()

print('\nEDA Analysis Complete! All visual assets and scores are exported to reports/eda/')
