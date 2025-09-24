import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from io import StringIO

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

# Create the dataset
data = """model,dataset,CoT,SoT,CoD,ToT,AoT
deepseek,aime,7.20%,13.00%,19.80%,8.40%,5.60%
deepseek,commonsenseqa,9.20%,37.17%,32.60%,13.20%,8.80%
deepseek,game24,11.20%,3.80%,17.20%,12.80%,11.60%
deepseek,gsm8k,57.60%,74.00%,33.80%,52.40%,27.40%
deepseek,logiqa,7.80%,19.00%,12.00%,7.80%,11.20%
gemma270m,aime,0.00%,0.00%,0.20%,0.00%,0.00%
gemma270m,commonsenseqa,0.00%,4.97%,2.80%,0.40%,0.00%
gemma270m,game24,0.00%,0.00%,0.00%,0.00%,0.00%
gemma270m,gsm8k,0.00%,0.80%,1.20%,0.20%,0.00%
gemma270m,logiqa,0.00%,5.20%,0.80%,0.40%,0.00%
gemma2b,aime,0.20%,0.20%,0.40%,0.20%,0.20%
gemma2b,commonsenseqa,58.60%,67.02%,65.80%,25.40%,64.00%
gemma2b,game24,0.00%,0.00%,0.00%,0.00%,0.00%
gemma2b,gsm8k,59.40%,25.00%,63.60%,30.80%,59.80%
gemma2b,logiqa,24.60%,34.60%,35.00%,19.40%,22.60%
gemma9b,aime,3.40%,3.80%,2.80%,3.80%,3.80%
gemma9b,commonsenseqa,61.60%,80.10%,62.60%,14.20%,63.20%
gemma9b,game24,0.00%,0.00%,0.00%,0.00%,0.00%
gemma9b,gsm8k,88.00%,78.00%,90.00%,85.20%,82.20%
gemma9b,logiqa,32.60%,44.80%,29.20%,21.80%,17.20%
gptoss120b,aime,33.40%,32.40%,28.40%,38.60%,35.20%
gptoss120b,commonsenseqa,76.80%,53.14%,65.60%,61.80%,70.40%
gptoss120b,game24,49.00%,65.40%,58.20%,59.20%,56.80%
gptoss120b,gsm8k,79.20%,50.40%,57.80%,74.20%,68.60%
gptoss120b,logiqa,30.60%,14.60%,9.40%,36.40%,38.20%
gptoss20b,aime,12.00%,35.80%,25.20%,32.40%,24.80%
gptoss20b,commonsenseqa,56.80%,62.30%,71.00%,55.20%,60.40%
gptoss20b,game24,39.40%,41.00%,36.80%,44.60%,47.20%
gptoss20b,gsm8k,77.29%,86.85%,81.81%,75.40%,73.80%
gptoss20b,logiqa,18.80%,27.60%,16.60%,24.20%,20.60%
llama3_8b,aime,0.60%,2.00%,1.80%,0.60%,0.20%
llama3_8b,commonsenseqa,65.60%,3.93%,46.80%,32.80%,37.40%
llama3_8b,game24,0.00%,0.60%,0.00%,0.40%,0.20%
llama3_8b,gsm8k,43.20%,0.20%,24.00%,18.60%,24.60%
llama3_8b,logiqa,15.20%,26.60%,15.20%,13.40%,13.40%
llama70b,aime,6.00%,6.00%,6.80%,7.40%,6.80%
llama70b,commonsenseqa,83.80%,78.80%,81.20%,80.60%,84.20%
llama70b,game24,4.60%,3.80%,4.60%,6.80%,9.60%
llama70b,gsm8k,73.60%,87.20%,87.20%,68.80%,72.60%
llama70b,logiqa,31.80%,50.00%,46.20%,28.40%,42.80%
mistral7b,aime,0.40%,0.00%,0.20%,0.20%,0.20%
mistral7b,commonsenseqa,43.80%,36.13%,25.20%,24.40%,18.80%
mistral7b,game24,0.20%,0.20%,0.10%,0.30%,0.10%
mistral7b,gsm8k,22.20%,25.60%,9.40%,16.20%,17.20%
mistral7b,logiqa,4.40%,18.60%,2.00%,13.80%,7.20%
phi,aime,2.60%,3.00%,3.00%,2.20%,2.40%
phi,commonsenseqa,71.80%,43.19%,70.00%,65.20%,68.60%
phi,game24,0.00%,0.40%,0.00%,0.00%,0.00%
phi,gsm8k,77.80%,74.60%,79.00%,70.40%,56.20%
phi,logiqa,23.00%,29.00%,29.40%,19.80%,17.80%
qwen0_5b,aime,1.00%,1.00%,0.80%,1.60%,0.00%
qwen0_5b,commonsenseqa,15.20%,13.09%,25.20%,18.20%,19.40%
qwen0_5b,game24,1.09%,1.36%,1.36%,0.27%,1.36%
qwen0_5b,gsm8k,43.40%,4.20%,48.60%,44.00%,27.20%
qwen0_5b,logiqa,11.20%,11.60%,17.00%,13.40%,15.00%
qwen3b,aime,14.00%,13.80%,15.40%,12.60%,14.20%
qwen3b,commonsenseqa,73.60%,74.35%,74.80%,51.20%,61.20%
qwen3b,game24,12.80%,9.00%,13.00%,8.60%,10.80%
qwen3b,gsm8k,83.40%,14.80%,85.40%,29.20%,58.40%
qwen3b,logiqa,35.60%,41.80%,31.40%,25.80%,23.40%
qwen7b,aime,24.40%,23.40%,25.60%,23.20%,23.40%
qwen7b,commonsenseqa,76.40%,73.04%,81.20%,75.20%,79.80%
qwen7b,game24,17.60%,24.40%,22.80%,16.40%,15.40%
qwen7b,gsm8k,92.40%,20.80%,92.80%,91.60%,92.00%
qwen7b,logiqa,40.00%,51.80%,47.80%,32.80%,29.40%
qwen32b,aime,31.40%,29.60%,31.80%,36.40%,34.80%
qwen32b,commonsenseqa,84.40%,85.34%,87.80%,70.20%,89.60%
qwen32b,game24,28.00%,26.20%,30.40%,33.80%,32.40%
qwen32b,gsm8k,94.60%,90.40%,94.80%,87.60%,84.20%
qwen32b,logiqa,56.50%,62.88%,54.87%,50.60%,48.80%
qwen72b,aime,32.32%,30.16%,33.93%,36.80%,35.60%
qwen72b,commonsenseqa,86.20%,88.74%,85.80%,68.40%,78.80%
qwen72b,game24,33.60%,26.00%,30.00%,31.20%,38.40%
qwen72b,gsm8k,91.16%,89.90%,91.08%,58.80%,76.20%
qwen72b,logiqa,36.60%,61.80%,45.60%,34.80%,32.40%"""

# Read the data
df = pd.read_csv(StringIO(data))

# Remove percentage signs and convert to float
reasoning_cols = ['CoT', 'SoT', 'CoD', 'ToT', 'AoT']
for col in reasoning_cols:
    df[col] = df[col].str.rstrip('%').astype(float)

# Define model groups
small_models = ['gemma270m', 'qwen0_5b', 'deepseek', 'gemma2b', 'qwen3b', 'phi']
medium_models = ['mistral7b', 'qwen7b', 'llama3_8b', 'gemma9b']
large_models = ['gptoss20b', 'qwen32b', 'llama70b', 'qwen72b', 'gptoss120b']

# Model display names
model_display_names = {
    'gemma270m': 'Gemma 270M',
    'qwen0_5b': 'Qwen 0.5B',
    'deepseek': 'DeepSeek-R1 1.5B',
    'gemma2b': 'Gemma 2B',
    'qwen3b': 'Qwen 3B',
    'phi': 'Phi 3.8B',
    'mistral7b': 'Mistral 7B',
    'qwen7b': 'Qwen 7B',
    'llama3_8b': 'LLaMA 3 8B',
    'gemma9b': 'Gemma 9B',
    'gptoss20b': 'GPT-OSS 20B',
    'qwen32b': 'Qwen 32B',
    'llama70b': 'LLaMA 70B',
    'qwen72b': 'Qwen 72B',
    'gptoss120b': 'GPT-OSS 120B'
}

# Dataset display names
dataset_display_names = {
    'aime': 'AIME',
    'commonsenseqa': 'CommonsenseQA',
    'game24': 'Game24',
    'gsm8k': 'GSM8K',
    'logiqa': 'LogiQA'
}

def create_heatmap_for_group(models_list, group_name, filename):
    """Create heatmap for a specific model group"""
    
    # Filter data for the specific model group
    group_df = df[df['model'].isin(models_list)].copy()
    
    # Create pivot table for heatmap
    pivot_data = []
    for model in models_list:
        if model in group_df['model'].values:
            model_data = group_df[group_df['model'] == model]
            for _, row in model_data.iterrows():
                for reasoning_style in reasoning_cols:
                    pivot_data.append({
                        'Model': model_display_names[model],
                        'Dataset': dataset_display_names[row['dataset']],
                        'Reasoning_Style': reasoning_style,
                        'Accuracy': row[reasoning_style]
                    })
    
    pivot_df = pd.DataFrame(pivot_data)
    
    # Create heatmap data with model-dataset combinations
    heatmap_data = pivot_df.pivot_table(
        index=['Model', 'Dataset'], 
        columns='Reasoning_Style', 
        values='Accuracy', 
        fill_value=0
    )
    
    # Create the plot
    plt.figure(figsize=(10, len(models_list) * 2.5))
    
    # Create custom colormap (white to red)
    colors = ['#ffffff', '#fff5f5', '#fed7d7', '#feb2b2', '#fc8181', '#f56565', '#e53e3e', '#c53030', '#9b2c2c']
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=100)
    
    # Create heatmap
    sns.heatmap(heatmap_data, 
                annot=True, 
                fmt='.1f', 
                cmap=cmap,
                cbar_kws={'label': 'Accuracy (%)'},
                linewidths=0.5,
                linecolor='white',
                square=False,
                annot_kws={'size': 8})
    
    plt.title(f'Reasoning Styles Performance - {group_name}\n({len(models_list)} models)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Reasoning Style', fontsize=12, fontweight='bold')
    plt.ylabel('Model - Dataset', fontsize=12, fontweight='bold')
    
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save as PDF
    plt.savefig(filename, format='pdf', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {filename}")

def create_barplot_for_group(models_list, group_name, filename):
    """Create bar plot showing average accuracy by reasoning style for each dataset in a group"""
    
    # Filter data for the specific model group
    group_df = df[df['model'].isin(models_list)].copy()
    
    # Calculate average accuracy for each dataset-reasoning style combination
    avg_data = []
    datasets = ['aime', 'commonsenseqa', 'game24', 'gsm8k', 'logiqa']
    
    for dataset in datasets:
        dataset_data = group_df[group_df['dataset'] == dataset]
        for reasoning_style in reasoning_cols:
            avg_accuracy = dataset_data[reasoning_style].mean()
            avg_data.append({
                'Dataset': dataset_display_names[dataset],
                'Reasoning_Style': reasoning_style,
                'Average_Accuracy': avg_accuracy
            })
    
    avg_df = pd.DataFrame(avg_data)
    
    # Create bar plot
    fig, axes = plt.subplots(1, 5, figsize=(20, 6))
    fig.suptitle(f'Average Accuracy by Reasoning Style - {group_name}\n(Averaged across {len(models_list)} models)', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    datasets_display = ['AIME', 'CommonsenseQA', 'Game24', 'GSM8K', 'LogiQA']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, dataset in enumerate(datasets_display):
        dataset_data = avg_df[avg_df['Dataset'] == dataset]
        
        # Create bar plot for this dataset
        bars = axes[i].bar(reasoning_cols, 
                          dataset_data['Average_Accuracy'].values,
                          color=colors,
                          alpha=0.8,
                          edgecolor='black',
                          linewidth=0.5)
        
        # Add value labels on top of bars
        for j, bar in enumerate(bars):
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        axes[i].set_title(dataset, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Reasoning Style', fontsize=10)
        axes[i].set_ylabel('Average Accuracy (%)', fontsize=10)
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].tick_params(axis='x', rotation=45)
        
        # Set y-axis limits for better comparison
        max_val = dataset_data['Average_Accuracy'].max()
        axes[i].set_ylim(0, max_val * 1.15)  # Add 15% padding for labels
    
    plt.tight_layout()
    
    # Save as PDF
    plt.savefig(filename, format='pdf', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved: {filename}")

def generate_all_visualizations():
    """Generate all 6 PDF visualizations"""
    
    print("Generating visualizations...")
    print("="*50)
    
    # Generate heatmaps (3 files)
    print("\n1. Generating Small Models Heatmap...")
    create_heatmap_for_group(small_models, 'Small-scale Models (<5B parameters)', 'small_models_heatmap.pdf')
    
    print("\n2. Generating Medium Models Heatmap...")
    create_heatmap_for_group(medium_models, 'Medium-scale Models (5B-15B parameters)', 'medium_models_heatmap.pdf')
    
    print("\n3. Generating Large Models Heatmap...")
    create_heatmap_for_group(large_models, 'Large-scale Models (>15B parameters)', 'large_models_heatmap.pdf')
    
    # Generate bar plots (3 files)
    print("\n4. Generating Small Models Bar Plot...")
    create_barplot_for_group(small_models, 'Small-scale Models (<5B parameters)', 'small_models_barplot.pdf')
    
    print("\n5. Generating Medium Models Bar Plot...")
    create_barplot_for_group(medium_models, 'Medium-scale Models (5B-15B parameters)', 'medium_models_barplot.pdf')
    
    print("\n6. Generating Large Models Bar Plot...")
    create_barplot_for_group(large_models, 'Large-scale Models (>15B parameters)', 'large_models_barplot.pdf')
    
    print("\n" + "="*50)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("="*50)
    print("\nFiles saved:")
    print("Heatmaps:")
    print("  - small_models_heatmap.pdf")
    print("  - medium_models_heatmap.pdf") 
    print("  - large_models_heatmap.pdf")
    print("\nBar Plots:")
    print("  - small_models_barplot.pdf")
    print("  - medium_models_barplot.pdf")
    print("  - large_models_barplot.pdf")
    print("\nAll files are in PDF format for LaTeX integration!")

# Run the analysis
if __name__ == "__main__":
    generate_all_visualizations()