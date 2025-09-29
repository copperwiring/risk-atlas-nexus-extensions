import matplotlib
matplotlib.use('Agg')     # <- no GUI windows (must be before importing pyplot)
import matplotlib.pyplot as plt
plt.ioff()  


import numpy as np
import os
import seaborn as sns
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.colors as mcolors


def plot_risk_heatmap(nested_risks_dict: dict, plot_dir: str, usecase: str):
    """
    Plot a heatmap showing risks identified by each stakeholder and paraphrase type.
    
    Args:
        nested_risks_dict (dict): Nested dictionary with structure:
            {
                'Stakeholder1': {
                    'ParaphraseType1': ['Risk1', 'Risk2', ...],
                    'ParaphraseType2': ['Risk3', ...],
                    ...
                },
                'Stakeholder2': {
                    ...
                },
                ...
            }
    """

    # Build the risk matrix from nested_risks_dict
    stakeholders = list(nested_risks_dict.keys())
    paraphrase_types = set()
    for stakeholder_data in nested_risks_dict.values():
        paraphrase_types.update(stakeholder_data.keys())
    paraphrase_types = sorted(list(paraphrase_types))

    # Get all unique risks
    all_risks = set()
    for stakeholder_data in nested_risks_dict.values():
        for risk_list in stakeholder_data.values():
            all_risks.update(risk_list)
    all_risks = sorted(list(all_risks))

    # Create x_labels (stakeholder_paraphrase combinations)
    x_labels = []
    stakeholder_names = []  # Track which stakeholder each column belongs to
    for stakeholder in stakeholders:
        for paraphrase_type in paraphrase_types:
            if paraphrase_type in nested_risks_dict[stakeholder]:
                x_labels.append(f"{stakeholder}_{paraphrase_type}")
                stakeholder_names.append(stakeholder)

    # Create risk matrix (risks x stakeholder_paraphrase combinations)
    risk_matrix = np.zeros((len(all_risks), len(x_labels)))
    for col, label in enumerate(x_labels):
        stakeholder = stakeholder_names[col]
        paraphrase_type = label.split('_', 1)[1]  # Get paraphrase type from label
        if paraphrase_type in nested_risks_dict[stakeholder]:
            risks_for_this_combo = nested_risks_dict[stakeholder][paraphrase_type]
            for risk in risks_for_this_combo:
                if risk in all_risks:
                    risk_idx = all_risks.index(risk)
                    risk_matrix[risk_idx, col] = 1

    # Create distinct colors for each stakeholder
    unique_stakeholders = list(set(stakeholder_names))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_stakeholders)))
    stakeholder_to_color = {stakeholder: colors[i] for i, stakeholder in enumerate(unique_stakeholders)}

    # Prepare a color for each stakeholder, white for 0 (no risk)
    stakeholder_colors = [stakeholder_to_color[stakeholder] for stakeholder in unique_stakeholders]
    cmap_colors = [(1,1,1)] + stakeholder_colors  # white for 0, then stakeholder colors

    # Map each column to its stakeholder index (for color)
    stakeholder_idx = {s: i+1 for i, s in enumerate(unique_stakeholders)}  # +1 because 0 is white
    cell_color_matrix = np.zeros_like(risk_matrix)
    for col, label in enumerate(x_labels):
        stakeholder = stakeholder_names[col]
        idx = stakeholder_idx[stakeholder]
        cell_color_matrix[:, col] = risk_matrix[:, col] * idx

    # Create colormap and norm
    cmap = ListedColormap(cmap_colors)
    norm = BoundaryNorm(np.arange(len(cmap_colors)+1)-0.5, len(cmap_colors))

    fig, ax = plt.subplots(figsize=(max(20, len(x_labels) * 0.8), max(12, len(all_risks) * 0.5)))
    im = ax.imshow(cell_color_matrix, cmap=cmap, norm=norm)

    # Add grid lines
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(all_risks)))

    # Add minor ticks for grid lines between cells
    ax.set_xticks(np.arange(len(x_labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(all_risks) + 1) - 0.5, minor=True)

    # Create grid lines
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)
    ax.tick_params(which='minor', size=0)  # Hide minor tick marks

    # Set major tick labels
    ax.set_xticklabels(x_labels, rotation=90, fontsize=10, ha='right')
    ax.set_yticklabels(all_risks, fontsize=10)

    # Add thicker border around the entire plot
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2)

    plt.title('Risk Matrix for All Stakeholders and Paraphrase Types', fontsize=16, pad=20)
    plt.xlabel('Stakeholder_ParaphraseType', fontsize=18)
    plt.ylabel('Risks Identified', fontsize=14)

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Add legend for stakeholders
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=stakeholder_to_color[s], label=s) for s in unique_stakeholders]
    plt.legend(handles=legend_handles, bbox_to_anchor=(1.01, 1), loc='upper left', title='Stakeholder')


    # Save the figure
    figure_path = f"{plot_dir}/{usecase.lower().replace(' ', '_')}_risk_heatmap.png"

    # delete existing file if it exists, dont delete directory
    if os.path.exists(figure_path):
        os.remove(figure_path)

    print(f"Saving heatmap to: {figure_path}")
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')

    # plt.show()
    plt.close(fig)
    plt.close()
    # close ax to prevent it from showing on screen
    plt.clf()

    return risk_matrix, unique_stakeholders, paraphrase_types, all_risks
