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
    Shows Others' comparison scores as box/scatter, and overlays MINE as a red star.
    """
    df = df.copy()
    
    # Split MINE and Others
    others_df = df[df['Subject'] != 'MINE']
    mine_df = df[df['Subject'] == 'MINE']
    has_mine = not mine_df.empty
    
    # Melt the dataframe for plotting Others
    melted_others = others_df.melt(
        id_vars=['PairName'], 
        value_vars=['Q1_Depth', 'Q2_Comfort'],
        var_name='Metric', 
        value_name='Score'
    )
    melted_others['Metric'] = melted_others['Metric'].map(METRICS)
    
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    metrics_list = list(METRICS.values())
    colors = ['#1f77b4', '#ff7f0e']
    
    # Ensure consistent pair name ordering
    pair_order = sorted(others_df['PairName'].unique())
    
    for i, metric in enumerate(metrics_list):
        ax = axes[i]
        metric_df = melted_others[melted_others['Metric'] == metric]
        
        # 1. Plot Others' Box Plot (excluding MINE)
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
            medianprops=dict(color=colors[i], linewidth=2.5),
            order=pair_order
        )
        
        # 2. Plot Others' Individual Points (Light Gray)
        sns.stripplot(
            data=metric_df, 
            x='PairName', 
            y='Score', 
            ax=ax, 
            color='#cccccc',      # Light gray for others
            size=5, 
            alpha=0.5,
            jitter=0.15,
            edgecolor='white',
            linewidth=0.5,
            order=pair_order
        )
        
        # 3. Highlight MINE (User) Score if exists
        if has_mine:
            # Get MINE's data for this metric
            metric_key = 'Q1_Depth' if 'Depth' in metric else 'Q2_Comfort'
            mine_metric_df = mine_df[['PairName', metric_key]].copy()
            
            # Map pair names to categorical x positions to ensure alignment
            x_coords = []
            y_coords = []
            for pair in pair_order:
                pair_score_rows = mine_metric_df[mine_metric_df['PairName'] == pair]
                if not pair_score_rows.empty:
                    x_coords.append(pair)
                    y_coords.append(pair_score_rows.iloc[0][metric_key])
            
            ax.scatter(
                x_coords,
                y_coords,
                color='#d62728',     # Vibrant red
                marker='*',          # Star shape
                s=150,               # Large size
                edgecolor='black',
                linewidth=0.8,
                label='MINE (You)',
                zorder=5             # Show on top
            )
            
        # Add labels and styling
        ax.set_title(f"Score Distribution per Comparison Card: {metric}", pad=12, fontweight='bold')
        ax.set_ylabel("Preference Score\n(Left preferred > 0 | Right preferred < 0)")
        ax.set_xlabel("")
        ax.set_ylim(-2.5, 2.5)
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray')
        
    axes[1].set_xlabel("Comparison Pair (A vs B)")
    plt.tight_layout()
    plt.savefig("card_distribution.png", dpi=300)
    plt.close()
    print("Saved card_distribution.png (updated with MINE highlight)")

def plot_parameter_rankings(scores_df):
    """
    Plot 2: Total scores per parameter using point markers (Others Mean) and background scatter,
    highlighting 'MINE' (user) scores as a distinct red star marker.
    """
    # Split MINE and Others
    others_df = scores_df[scores_df['Subject'] != 'MINE']
    mine_df = scores_df[scores_df['Subject'] == 'MINE']
    has_mine = not mine_df.empty
    
    # Restructure Others data for stripplot
    records = []
    for _, row in others_df.iterrows():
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
    melted_df['Metric'] = melted_df['Metric'].map({'Depth': 'Depth Score (Q1)', 'Comfort': 'Comfort Score (Q2)'})
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    metrics = ['Depth Score (Q1)', 'Comfort Score (Q2)']
    colors = ['#1f77b4', '#ff7f0e']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        metric_df = melted_df[melted_df['Metric'] == metric]
        
        # 1. Plot Others' individual points (scatter)
        sns.stripplot(
            data=metric_df,
            x='Parameter',
            y='Total Score',
            ax=ax,
            color='#b3b3b3',     # Light gray for others
            size=5,
            alpha=0.4,
            jitter=0.18,
            edgecolor='white',
            linewidth=0.5,
            order=[str(p) for p in PARAMETERS]
        )
        
        # 2. Plot Others' Mean and SD
        sns.pointplot(
            data=metric_df,
            x='Parameter',
            y='Total Score',
            ax=ax,
            errorbar='sd',
            linestyle='none',
            capsize=0.15,
            color=colors[i],
            markers='D',
            markersize=8,
            err_kws={'linewidth': 2.0},
            order=[str(p) for p in PARAMETERS]
        )
        
        # 3. Highlight MINE (User) score if exists
        if has_mine:
            mine_row = mine_df.iloc[0]
            mine_x = []
            mine_y = []
            metric_key = 'Depth' if 'Depth' in metric else 'Comfort'
            for p in PARAMETERS:
                mine_x.append(str(p))
                mine_y.append(mine_row[f"{metric_key}_{p}"])
                
            ax.scatter(
                mine_x,
                mine_y,
                color='#d62728',     # Vibrant red
                marker='*',          # Star shape
                s=150,               # Large size
                edgecolor='black',
                linewidth=0.8,
                label='MINE (You)',
                zorder=5             # Bring to front
            )
            
        ax.set_title(f"Overall Preference: {metric}", pad=15, fontweight='bold')
        ax.set_ylabel("Aggregated Score" if i == 0 else "")
        ax.set_xlabel("Parameter Value", labelpad=10)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.4)
        
        ax.set_ylim(-6.5, 6.5)
        ax.set_yticks([-6, -4, -2, 0, 2, 4, 6])
        
        # Add legend to distinguish MINE and Others
        ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='lightgray')
        
    plt.tight_layout()
    plt.savefig("parameter_ranking.png", dpi=300)
    plt.close()
    print("Saved parameter_ranking.png (updated with MINE highlight)")

def plot_tradeoff_map(scores_df):
    """
    Plot 3: Trade-off map showing Others Mean with SD bars, and overlaying MINE's individual tradeoff curve.
    """
    others_df = scores_df[scores_df['Subject'] != 'MINE']
    mine_df = scores_df[scores_df['Subject'] == 'MINE']
    has_mine = not mine_df.empty
    
    # Calculate means and standard deviations for Others
    summary = []
    for p in PARAMETERS:
        depth_vals = others_df[f"Depth_{p}"]
        comfort_vals = others_df[f"Comfort_{p}"]
        
        summary.append({
            'Parameter': p,
            'Depth_Mean': depth_vals.mean(),
            'Depth_SD': depth_vals.std(),
            'Comfort_Mean': comfort_vals.mean(),
            'Comfort_SD': comfort_vals.std()
        })
    summary_df = pd.DataFrame(summary)
    
    plt.figure(figsize=(9, 8))
    
    # Colors for parameters
    colors = {65: '#d62728', 60: '#bcbd22', 55: '#2ca02c', 50: '#1f77b4'}
    
    # 1. Plot Others' points with SD error bars
    for _, row in summary_df.iterrows():
        p = int(row['Parameter'])
        plt.errorbar(
            row['Depth_Mean'],
            row['Comfort_Mean'],
            xerr=row['Depth_SD'],
            yerr=row['Comfort_SD'],
            fmt='o',
            color=colors[p],
            ecolor='#cccccc',
            elinewidth=1.0,
            capsize=3,
            markersize=9,
            markeredgecolor='black',
            label=f"Others: Parameter {p}",
            alpha=0.6
        )
        # Annotate Others
        plt.annotate(
            f" {p}",
            (row['Depth_Mean'], row['Comfort_Mean']),
            textcoords="offset points",
            xytext=(10, -5),
            ha='left',
            fontsize=10,
            color=colors[p],
            alpha=0.7
        )
        
    # 2. Plot MINE's individual parameters and connect them with a dashed line
    if has_mine:
        mine_row = mine_df.iloc[0]
        mine_depths = [mine_row[f"Depth_{p}"] for p in PARAMETERS]
        mine_comforts = [mine_row[f"Comfort_{p}"] for p in PARAMETERS]
        
        # Plot individual points for MINE as red stars
        for i, p in enumerate(PARAMETERS):
            plt.scatter(
                mine_depths[i],
                mine_comforts[i],
                color=colors[p],
                marker='*',
                s=180,
                edgecolor='black',
                linewidth=0.8,
                label=f"MINE: Parameter {p}" if i == 0 else "", # Add label once
                zorder=10
            )
            # Annotate MINE
            plt.annotate(
                f" {p}(MINE)",
                (mine_depths[i], mine_comforts[i]),
                textcoords="offset points",
                xytext=(12, 5),
                ha='left',
                fontweight='bold',
                fontsize=11,
                color='black',
                zorder=11
            )
            
        # Draw dotted line connecting MINE's path: 50 -> 55 -> 60 -> 65
        # Sort by parameter to make the line logical
        sorted_p_indices = np.argsort(PARAMETERS)
        sorted_depths = [mine_depths[idx] for idx in sorted_p_indices]
        sorted_comforts = [mine_comforts[idx] for idx in sorted_p_indices]
        plt.plot(
            sorted_depths,
            sorted_comforts,
            linestyle=':',
            color='#d62728',
            linewidth=1.5,
            alpha=0.8,
            label="MINE's Trend",
            zorder=9
        )
        
    # Formatting
    plt.title("Trade-off Map: Others vs MINE\n(Ideal zone is top-right | Stars represent MINE)", pad=15, fontweight='bold')
    plt.xlabel("Natural Depth Score (Q1)")
    plt.ylabel("Visual Comfort Score (Q2)")
    
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    plt.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Shade top-right quadrant
    xlim = plt.xlim()
    ylim = plt.ylim()
    plt.axvspan(0, max(xlim[1], 1), ymin=0.5, ymax=1.0, color='lightgreen', alpha=0.08, label='Optimal Balance Zone')
    
    # Clean legend: only keep unique labels
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='lower left', frameon=True, facecolor='white', edgecolor='lightgray')
    
    plt.tight_layout()
    plt.savefig("tradeoff_map.png", dpi=300)
    plt.close()
    print("Saved tradeoff_map.png (updated with MINE tradeoff)")

def save_summary_table_md(scores_df):
    """
    Save numerical summary as a markdown table file, comparing Others vs MINE.
    """
    others_df = scores_df[scores_df['Subject'] != 'MINE']
    mine_df = scores_df[scores_df['Subject'] == 'MINE']
    has_mine = not mine_df.empty
    
    summary_data = []
    for p in PARAMETERS:
        # Others stats
        d_mean = others_df[f"Depth_{p}"].mean()
        d_sd = others_df[f"Depth_{p}"].std()
        c_mean = others_df[f"Comfort_{p}"].mean()
        c_sd = others_df[f"Comfort_{p}"].std()
        
        # MINE stats
        mine_d = mine_df.iloc[0][f"Depth_{p}"] if has_mine else 0.0
        mine_c = mine_df.iloc[0][f"Comfort_{p}"] if has_mine else 0.0
        
        row_dict = {
            'Parameter': f"**{p}**",
            'Depth (Others Mean)': f"{d_mean:.2f}",
            'Depth (Others SD)': f"{d_sd:.2f}",
            'Depth (MINE)': f"{mine_d:.2f}" if has_mine else "N/A",
            'Comfort (Others Mean)': f"{c_mean:.2f}",
            'Comfort (Others SD)': f"{c_sd:.2f}",
            'Comfort (MINE)': f"{mine_c:.2f}" if has_mine else "N/A",
            'Total (Others)': f"{d_mean + c_mean:.2f}",
            'Total (MINE)': f"{mine_d + mine_c:.2f}" if has_mine else "N/A"
        }
        summary_data.append(row_dict)
        
    df_summary = pd.DataFrame(summary_data)
    md_table = df_summary.to_markdown(index=False)
    
    # Calculate values dynamically for conclusion
    d_means = {p: others_df[f"Depth_{p}"].mean() for p in PARAMETERS}
    c_means = {p: others_df[f"Comfort_{p}"].mean() for p in PARAMETERS}
    c_sds = {p: others_df[f"Comfort_{p}"].std() for p in PARAMETERS}
    
    mine_text = ""
    if has_mine:
        mine_row = mine_df.iloc[0]
        mine_totals = {p: mine_row[f"Depth_{p}"] + mine_row[f"Comfort_{p}"] for p in PARAMETERS}
        mine_best = max(mine_totals, key=mine_totals.get)
        
        mine_text = f"""
### 👤 自分（MINE）の個別結果
* あなたの総合得点が最も高かったのは **「{mine_best}」**（合計得点: {mine_totals[mine_best]:.2f}）でした。
* **全体平均との比較**:
  * 全体平均の最適値「55」に対して、あなたの評価がどうであったかを比較することで、あなた自身の「立体感に対する感度」や「目の疲れやすさ（特性）」を把握できます。
"""
        
    content = f"""# 3D映像パラメータ評価 数値集計表 (Others vs MINE)

一対比較実験から得られた各パラメータ（映像設定値）の「他者平均（Others）」と「自分自身（MINE）」の評価スコアを比較した表です。

## スコア一覧表

{md_table}

* **各項目の説明**:
  * **Parameter**: 映像の設定値（65, 60, 55, 50）。
  * **Others Mean / SD**: 他者平均における「平均値」と「標準偏差（ばらつき）」。
  * **MINE**: あなた自身の評価得点。
  * **Total**: 「立体感 ＋ 見やすさ」の合算値（総合的な満足度の目安）。

## 分析の結論

### 👥 一般被験者（Others）の傾向
* **最優秀設定（ベストバランス）**: **「55」**
  * 立体感（{d_means[55]:.2f}）と見やすさ（{c_means[55]:.2f}）のどちらにおいても高いプラス評価を獲得しています。合計点（{d_means[55]+c_means[55]:.2f}）も最も高く、最もバランスの良い推奨設定です。
* **次点**: **「50」**
  * 立体感（{d_means[50]:.2f}）が最も高く評価されていますが、見やすさ（{c_means[50]:.2f}）は55より控えめです。合計点（{d_means[50]+c_means[50]:.2f}）は2位となっています。
* **最下位設定（非推奨）**: **「60」**
  * 立体感（{d_means[60]:.2f}）と見やすさ（{c_means[60]:.2f}）ともに低い評価です。特に見やすさの標準偏差（{c_sds[60]:.2f}）が非常に大きく、個人差が非常に激しい設定と言えます。
{mine_text}
"""
    
    with open("summary_table.md", "w", encoding="utf-8") as f:
        f.write(content)
    print("Saved summary_table.md")

def plot_summary_table_img(scores_df):
    """
    Create a beautiful image of the summary table and save it as summary_table.png, comparing Others vs MINE.
    """
    others_df = scores_df[scores_df['Subject'] != 'MINE']
    mine_df = scores_df[scores_df['Subject'] == 'MINE']
    has_mine = not mine_df.empty
    
    # Create data
    data = []
    for p in PARAMETERS:
        d_mean = others_df[f"Depth_{p}"].mean()
        d_sd = others_df[f"Depth_{p}"].std()
        c_mean = others_df[f"Comfort_{p}"].mean()
        c_sd = others_df[f"Comfort_{p}"].std()
        total_others = d_mean + c_mean
        
        mine_d = mine_df.iloc[0][f"Depth_{p}"] if has_mine else 0.0
        mine_c = mine_df.iloc[0][f"Comfort_{p}"] if has_mine else 0.0
        total_mine = mine_d + mine_c
        
        data.append([
            str(p),
            f"{d_mean:.2f} ± {d_sd:.2f}",
            f"{mine_d:.1f}" if has_mine else "N/A",
            f"{c_mean:.2f} ± {c_sd:.2f}",
            f"{mine_c:.1f}" if has_mine else "N/A",
            f"{total_others:.2f}",
            f"{total_mine:.1f}" if has_mine else "N/A"
        ])
        
    col_labels = [
        'Param',
        'Depth (Others)\n(Mean ± SD)',
        'Depth\n(MINE)',
        'Comfort (Others)\n(Mean ± SD)',
        'Comfort\n(MINE)',
        'Total\n(Others)',
        'Total\n(MINE)'
    ]
    
    fig, ax = plt.subplots(figsize=(9.5, 3.2), dpi=300)
    ax.axis('tight')
    ax.axis('off')
    
    # Create matplotlib table
    table = ax.table(
        cellText=data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center'
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.8)
    
    # Cell coloring and lines
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            # Header cell style
            cell.set_text_props(fontweight='bold', color='white')
            cell.set_facecolor('#1f77b4') # steel blue header
            cell.set_edgecolor('white')
        else:
            # Data cells style
            cell.set_edgecolor('#e0e0e0')
            # Alternate row background colors
            if row % 2 == 0:
                cell.set_facecolor('#f7f7f7')
            else:
                cell.set_facecolor('white')
                
            # Highlight parameter 55 row as green
            if data[row-1][0] == '55':
                cell.set_facecolor('#e2f0d9')  # Soft light green
                cell.set_text_props(fontweight='bold')
                
    plt.title("Statistical Summary of 3D Parameter Comparison", pad=10, fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.savefig("summary_table.png", bbox_inches='tight')
    plt.close()
    print("Saved summary_table.png")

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
        
        # Output summary table (Markdown)
        save_summary_table_md(scores_df)
        
        # Output summary table (Image)
        plot_summary_table_img(scores_df)
        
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
