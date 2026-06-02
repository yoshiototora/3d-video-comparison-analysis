import os
import re
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for professional aesthetic
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 150
})

# Define parameters
PARAMETERS = [65, 60, 55, 50]
METRICS = {
    'Q1_Depth': 'Depth Score',
    'Q2_Comfort': 'Comfort Score'
}

def parse_pair(file_name_attr):
    """
    Parse parameters from ActualFileName.
    Example: '65vs60_60' -> (65, 60)
             '60vs50' -> (60, 50)
    """
    match = re.search(r'(\d+)vs(\d+)', file_name_attr)
    if match:
        p1 = int(match.group(1))
        p2 = int(match.group(2))
        return p1, p2
    else:
        raise ValueError(f"Could not parse parameters from filename: {file_name_attr}")

def load_data():
    """
    Load all CSV files in the current directory and parse them.
    Each file represents one subject.
    """
    csv_files = glob.glob("*.csv")
    if not csv_files:
        raise FileNotFoundError("No CSV files found in the current directory.")
    
    all_records = []
    
    for file_path in csv_files:
        subject = os.path.splitext(os.path.basename(file_path))[0]
        df = pd.read_csv(file_path)
        
        # Clean columns just in case of spaces
        df.columns = [c.strip() for c in df.columns]
        
        for _, row in df.iterrows():
            p1, p2 = parse_pair(row['ActualFileName'])
            
            all_records.append({
                'Subject': subject,
                'DisplayOrder': row['DisplayOrder'],
                'PairName': f"{p1} vs {p2}",
                'P1': p1,
                'P2': p2,
                'FirstPresent': row['FirstPresent'],
                'Q1_Depth': row['Q1_Depth'],
                'Q2_Comfort': row['Q2_Comfort']
            })
            
    return pd.DataFrame(all_records)

def calculate_scores(df):
    """
    Calculate total preference scores for each parameter per subject.
    For a pair (P1, P2) with score S:
      P1 gets +S points
      P2 gets -S points
    """
    subjects = df['Subject'].unique()
    score_records = []
    
    for subject in subjects:
        sub_df = df[df['Subject'] == subject]
        
        # Initialize scores for all parameters
        subject_scores = {
            'Subject': subject,
            **{f"Depth_{p}": 0.0 for p in PARAMETERS},
            **{f"Comfort_{p}": 0.0 for p in PARAMETERS}
        }
        
        for _, row in sub_df.iterrows():
            p1 = row['P1']
            p2 = row['P2']
            
            # Depth score contribution
            d_score = row['Q1_Depth']
            subject_scores[f"Depth_{p1}"] += d_score
            subject_scores[f"Depth_{p2}"] -= d_score
            
            # Comfort score contribution
            c_score = row['Q2_Comfort']
            subject_scores[f"Comfort_{p1}"] += c_score
            subject_scores[f"Comfort_{p2}"] -= c_score
            
        score_records.append(subject_scores)
        
    return pd.DataFrame(score_records)

def plot_card_distributions(df):
    """
    Plot 1: Score distribution for each paired comparison card.
    Shows raw comparison scores for Q1_Depth and Q2_Comfort.
    """
    # Create unified Card name sorted consistently
    df = df.copy()
    
    # Melt the dataframe for plotting
    melted_df = df.melt(
        id_vars=['PairName'], 
        value_vars=['Q1_Depth', 'Q2_Comfort'],
        var_name='Metric', 
        value_name='Score'
    )
    melted_df['Metric'] = melted_df['Metric'].map(METRICS)
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    metrics_list = list(METRICS.values())
    colors = ['#1f77b4', '#ff7f0e']
    
    for i, metric in enumerate(metrics_list):
        ax = axes[i]
        metric_df = melted_df[melted_df['Metric'] == metric]
        
        # Plot box plot with strip plot overlaid
        sns.boxplot(
            data=metric_df, 
            x='PairName', 
            y='Score', 
            ax=ax, 
            color='white',
            fliersize=0,
            boxprops=dict(edgecolor='gray'),
            whiskerprops=dict(color='gray'),
            capprops=dict(color='gray'),
            medianprops=dict(color=colors[i], linewidth=2.5)
        )
        
        sns.stripplot(
            data=metric_df, 
            x='PairName', 
            y='Score', 
            ax=ax, 
            color=colors[i], 
            size=6, 
            jitter=0.15, 
            alpha=0.7
        )
        
        # Add labels and styling
        ax.set_title(f"Score Distribution per Comparison Card: {metric}", pad=12)
        ax.set_ylabel("Preference Score\n(Left preferred > 0 | Right preferred < 0)")
        ax.set_xlabel("")
        ax.set_ylim(-2.5, 2.5)
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        
    axes[1].set_xlabel("Comparison Pair (A vs B)")
    plt.tight_layout()
    plt.savefig("card_distribution.png", dpi=300)
    plt.close()
    print("Saved card_distribution.png")

def plot_parameter_rankings(scores_df):
    """
    Plot 2: Total scores per parameter (mean + standard deviation).
    Shows overall ranking and individual variance.
    """
    # Restructure data for easier plotting with seaborn
    records = []
    for _, row in scores_df.iterrows():
        subject = row['Subject']
        for p in PARAMETERS:
            records.append({
                'Subject': subject,
                'Parameter': str(p),
                'Depth': row[f"Depth_{p}"],
                'Comfort': row[f"Comfort_{p}"]
            })
    long_df = pd.DataFrame(records)
    melted_df = long_df.melt(
        id_vars=['Subject', 'Parameter'],
        value_vars=['Depth', 'Comfort'],
        var_name='Metric',
        value_name='Total Score'
    )
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    metrics = ['Depth', 'Comfort']
    colors = ['#1f77b4', '#ff7f0e']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        metric_df = melted_df[melted_df['Metric'] == metric]
        
        # Plot bar chart with error bars (standard deviation)
        sns.barplot(
            data=metric_df,
            x='Parameter',
            y='Total Score',
            ax=ax,
            errorbar='sd',
            capsize=0.1,
            color=colors[i],
            alpha=0.8,
            edgecolor='black',
            linewidth=1.2,
            order=[str(p) for p in PARAMETERS]
        )
        
        # Overlay individual points to see distribution
        sns.stripplot(
            data=metric_df,
            x='Parameter',
            y='Total Score',
            ax=ax,
            color='black',
            size=4,
            alpha=0.5,
            jitter=0.1,
            order=[str(p) for p in PARAMETERS]
        )
        
        ax.set_title(f"Overall Preference Score: {metric}", pad=12)
        ax.set_ylabel("Aggregated Score" if i == 0 else "")
        ax.set_xlabel("Parameter Value")
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
        
    plt.tight_layout()
    plt.savefig("parameter_ranking.png", dpi=300)
    plt.close()
    print("Saved parameter_ranking.png")

def plot_tradeoff_map(scores_df):
    """
    Plot 3: Trade-off map (Depth vs Comfort).
    Plots mean scores on a 2D space with Standard Error / Standard Deviation bars.
    Provides the core visualization for finding the optimal value.
    """
    # Calculate means and standard deviations
    summary = []
    for p in PARAMETERS:
        depth_vals = scores_df[f"Depth_{p}"]
        comfort_vals = scores_df[f"Comfort_{p}"]
        
        summary.append({
            'Parameter': p,
            'Depth_Mean': depth_vals.mean(),
            'Depth_SD': depth_vals.std(),
            'Depth_SE': depth_vals.sem(),
            'Comfort_Mean': comfort_vals.mean(),
            'Comfort_SD': comfort_vals.std(),
            'Comfort_SE': comfort_vals.sem()
        })
    summary_df = pd.DataFrame(summary)
    
    plt.figure(figsize=(8, 7))
    
    # Premium color palette for parameters
    colors = {65: '#d62728', 60: '#bcbd22', 55: '#2ca02c', 50: '#1f77b4'}
    
    # Plot trade-off points with error bars (Standard Deviation to show individual variation)
    for _, row in summary_df.iterrows():
        p = int(row['Parameter'])
        
        # Draw error bars
        plt.errorbar(
            row['Depth_Mean'],
            row['Comfort_Mean'],
            xerr=row['Depth_SD'],
            yerr=row['Comfort_SD'],
            fmt='o',
            color=colors[p],
            ecolor='gray',
            elinewidth=1.2,
            capsize=4,
            markersize=10,
            markeredgecolor='black',
            label=f"Parameter {p}",
            alpha=0.9
        )
        
        # Annotate parameter value next to the point
        plt.annotate(
            f" {p}",
            (row['Depth_Mean'], row['Comfort_Mean']),
            textcoords="offset points",
            xytext=(10, 5),
            ha='left',
            fontweight='bold',
            fontsize=12,
            color=colors[p]
        )
        
    # Formatting
    plt.title("Trade-off Map: Depth vs Comfort\n(Ideal zone is top-right)", pad=15)
    plt.xlabel("Natural Depth Score (Q1)")
    plt.ylabel("Visual Comfort Score (Q2)")
    
    # Cross at (0,0) as a reference line
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Shade quadrants for clarity
    xlim = plt.xlim()
    ylim = plt.ylim()
    
    # Shade top-right quadrant (Best balance zone)
    plt.axvspan(0, max(xlim[1], 1), ymin=0.5, ymax=1.0, color='lightgreen', alpha=0.08, label='Optimal Balance Zone')
    
    plt.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='lightgray')
    plt.tight_layout()
    plt.savefig("tradeoff_map.png", dpi=300)
    plt.close()
    print("Saved tradeoff_map.png")

def main():
    print("=== Starting 3D Parameter Comparison Analysis ===")
    try:
        df = load_data()
        print(f"Successfully loaded data. Found {len(df['Subject'].unique())} subjects.")
        
        # Output card distributions
        plot_card_distributions(df)
        
        # Calculate subject-level aggregated scores
        scores_df = calculate_scores(df)
        
        # Output parameter rankings
        plot_parameter_rankings(scores_df)
        
        # Output trade-off map
        plot_tradeoff_map(scores_df)
        
        # Display numerical summary
        print("\n=== Numerical Summary (Mean ± SD) ===")
        print(f"{'Parameter':<10} | {'Depth (Q1)':<20} | {'Comfort (Q2)':<20}")
        print("-" * 60)
        for p in PARAMETERS:
            d_mean = scores_df[f"Depth_{p}"].mean()
            d_sd = scores_df[f"Depth_{p}"].std()
            c_mean = scores_df[f"Comfort_{p}"].mean()
            c_sd = scores_df[f"Comfort_{p}"].std()
            print(f"{p:<10} | {d_mean:>7.2f} ± {d_sd:<10.2f} | {c_mean:>7.2f} ± {c_sd:<10.2f}")
            
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
