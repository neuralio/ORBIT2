import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import matplotlib.lines as mlines

def create_pipeline_diagram():
    """Create a visual diagram of the normalization and inference pipeline"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(5, 11.5, 'Weather Downscaling Pipeline', 
            fontsize=20, fontweight='bold', ha='center')
    
    # Training Phase
    ax.text(2.5, 10.5, 'TRAINING PHASE', fontsize=14, fontweight='bold', ha='center', color='blue')
    
    # Input data boxes
    inputs = [
        ('GEFS Data\n(50km)', 0.5, 9),
        ('WRF Data\n(2km)', 0.5, 8),
        ('Static\nPredictors', 0.5, 7),
        ('Dynamic\nPredictors', 0.5, 6)
    ]
    
    for text, x, y in inputs:
        box = FancyBboxPatch((x, y-0.3), 1.5, 0.6, 
                            boxstyle="round,pad=0.1",
                            facecolor='lightblue', 
                            edgecolor='blue', linewidth=2)
        ax.add_patch(box)
        ax.text(x+0.75, y, text, ha='center', va='center', fontsize=10)
    
    # Normalization box
    norm_box = FancyBboxPatch((3, 6.5), 2, 2, 
                             boxstyle="round,pad=0.1",
                             facecolor='lightyellow', 
                             edgecolor='orange', linewidth=2)
    ax.add_patch(norm_box)
    ax.text(4, 7.5, 'Compute\nNormalization\nStatistics', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Arrows to normalization
    for y in [9, 8, 7, 6]:
        arrow = FancyArrowPatch((2, y), (3, 7.5),
                               connectionstyle="arc3,rad=0.2",
                               arrowstyle='->', mutation_scale=20, lw=2)
        ax.add_patch(arrow)
    
    # Model training box
    model_box = FancyBboxPatch((6, 7), 2, 1, 
                              boxstyle="round,pad=0.1",
                              facecolor='lightgreen', 
                              edgecolor='green', linewidth=2)
    ax.add_patch(model_box)
    ax.text(7, 7.5, 'Reslim Model\nTraining', ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Arrow from normalization to model
    arrow = FancyArrowPatch((5, 7.5), (6, 7.5),
                           arrowstyle='->', mutation_scale=20, lw=2)
    ax.add_patch(arrow)
    
    # Save outputs
    save_boxes = [
        ('normalizer.pkl', 3, 5),
        ('best.pt', 6, 5.5),
        ('checkpoints', 6, 4.5)
    ]
    
    for text, x, y in save_boxes:
        box = FancyBboxPatch((x, y-0.2), 2, 0.4, 
                            boxstyle="round,pad=0.05",
                            facecolor='lightcoral', 
                            edgecolor='red', linewidth=1)
        ax.add_patch(box)
        ax.text(x+1, y, text, ha='center', va='center', fontsize=9)
    
    # Arrows to save
    arrow1 = FancyArrowPatch((4, 6.5), (4, 5.2),
                            arrowstyle='->', mutation_scale=20, lw=2, color='red')
    ax.add_patch(arrow1)
    
    arrow2 = FancyArrowPatch((7, 7), (7, 5.7),
                            arrowstyle='->', mutation_scale=20, lw=2, color='red')
    ax.add_patch(arrow2)
    
    # Inference Phase
    ax.text(7.5, 10.5, 'INFERENCE PHASE', fontsize=14, fontweight='bold', ha='center', color='purple')
    
    # Load saved files
    ax.text(5, 3.5, 'Load Saved Files:', fontsize=11, fontweight='bold', ha='center')
    
    # New data
    new_data_box = FancyBboxPatch((8.5, 8.5), 1.5, 1.5, 
                                 boxstyle="round,pad=0.1",
                                 facecolor='lavender', 
                                 edgecolor='purple', linewidth=2)
    ax.add_patch(new_data_box)
    ax.text(9.25, 9.25, 'New\nGEFS+WRF\nData', ha='center', va='center', fontsize=10)
    
    # Normalization application
    norm_app_box = FancyBboxPatch((8.5, 6.5), 1.5, 1, 
                                 boxstyle="round,pad=0.1",
                                 facecolor='lightyellow', 
                                 edgecolor='orange', linewidth=2)
    ax.add_patch(norm_app_box)
    ax.text(9.25, 7, 'Apply\nNormalization', ha='center', va='center', fontsize=10)
    
    # Arrow from new data to normalization
    arrow = FancyArrowPatch((9.25, 8.5), (9.25, 7.5),
                           arrowstyle='->', mutation_scale=20, lw=2)
    ax.add_patch(arrow)
    
    # Model inference
    inf_box = FancyBboxPatch((8.5, 4.5), 1.5, 1, 
                            boxstyle="round,pad=0.1",
                            facecolor='lightgreen', 
                            edgecolor='green', linewidth=2)
    ax.add_patch(inf_box)
    ax.text(9.25, 5, 'Model\nInference', ha='center', va='center', fontsize=10)
    
    # Arrow from normalization to inference
    arrow = FancyArrowPatch((9.25, 6.5), (9.25, 5.5),
                           arrowstyle='->', mutation_scale=20, lw=2)
    ax.add_patch(arrow)
    
    # Denormalization
    denorm_box = FancyBboxPatch((8.5, 2.5), 1.5, 1, 
                               boxstyle="round,pad=0.1",
                               facecolor='lightyellow', 
                               edgecolor='orange', linewidth=2)
    ax.add_patch(denorm_box)
    ax.text(9.25, 3, 'Denormalize\nOutput', ha='center', va='center', fontsize=10)
    
    # Arrow from inference to denormalization
    arrow = FancyArrowPatch((9.25, 4.5), (9.25, 3.5),
                           arrowstyle='->', mutation_scale=20, lw=2)
    ax.add_patch(arrow)
    
    # Final output
    output_box = FancyBboxPatch((8.5, 0.5), 1.5, 1, 
                               boxstyle="round,pad=0.1",
                               facecolor='lightblue', 
                               edgecolor='blue', linewidth=2)
    ax.add_patch(output_box)
    ax.text(9.25, 1, '2km\nTemperature\n(Kelvin)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Arrow to final output
    arrow = FancyArrowPatch((9.25, 2.5), (9.25, 1.5),
                           arrowstyle='->', mutation_scale=20, lw=2)
    ax.add_patch(arrow)
    
    # Connect saved files to inference
    arrow1 = FancyArrowPatch((5, 5), (8.5, 7),
                            connectionstyle="arc3,rad=-0.3",
                            arrowstyle='->', mutation_scale=15, lw=1.5, 
                            linestyle='dashed', color='gray')
    ax.add_patch(arrow1)
    
    arrow2 = FancyArrowPatch((8, 5), (8.5, 5),
                            connectionstyle="arc3,rad=-0.2",
                            arrowstyle='->', mutation_scale=15, lw=1.5, 
                            linestyle='dashed', color='gray')
    ax.add_patch(arrow2)
    
    # Add legend
    train_patch = mpatches.Patch(color='lightblue', label='Input/Output Data')
    process_patch = mpatches.Patch(color='lightyellow', label='Normalization Process')
    model_patch = mpatches.Patch(color='lightgreen', label='Model Operations')
    save_patch = mpatches.Patch(color='lightcoral', label='Saved Files')
    
    ax.legend(handles=[train_patch, process_patch, model_patch, save_patch],
             loc='lower left', frameon=True, fancybox=True)
    
    # Add notes
    notes = [
        "• Normalization statistics computed once during training",
        "• Same statistics used for all inference",
        "• Model expects 13 normalized input channels",
        "• Output must be denormalized to get Kelvin temperatures"
    ]
    
    y_pos = 0.2
    for note in notes:
        ax.text(0.5, y_pos, note, fontsize=9, style='italic')
        y_pos -= 0.3
    
    plt.tight_layout()
    return fig

# Create and save the diagram
if __name__ == "__main__":
    fig = create_pipeline_diagram()
    fig.savefig('downscaling_pipeline_diagram.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
