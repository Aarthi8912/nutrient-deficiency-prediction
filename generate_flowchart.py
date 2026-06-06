import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_flowchart():
    # Set up the figure
    fig, ax = plt.subplots(figsize=(8, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')

    # Styling constants
    box_width = 6
    box_height = 1.2
    center_x = 5
    start_y = 12.5
    spacing = 2.0

    # Boxes definitions
    steps = [
        "NFHS-5 Patient Input Data\n(14 Clinical & Dietary Features)",
        "Denoising Autoencoder Module\n(Latent Manifold Representation)",
        "Feature-Guided Attention Mechanism\n(Biomarker Prioritization)",
        "Multi-Task Learning Deep Head\n(Joint Class. & Regression Optimization)",
        "Final Clinical Assessment Output\n(3-Tier Triage & Severity Score)",
        "Explainable AI (XAI)\n(Diagnostic Attribution Mapping)"
    ]

    # Draw boxes and arrows
    for i, text in enumerate(steps):
        y = start_y - (i * spacing)
        
        # Add Rectangle
        rect = patches.Rectangle(
            (center_x - box_width/2, y - box_height/2),
            box_width, box_height,
            linewidth=2, edgecolor='black', facecolor='white', zorder=2
        )
        ax.add_patch(rect)
        
        # Add Text
        ax.text(
            center_x, y, text,
            ha='center', va='center', fontsize=12, family='serif', weight='bold', wrap=True, zorder=3
        )

        # Add Arrow (except for last box)
        if i < len(steps) - 1:
            next_y = start_y - ((i + 1) * spacing)
            ax.annotate('', 
                        xy=(center_x, next_y + box_height/2 + 0.1), 
                        xytext=(center_x, y - box_height/2 - 0.1),
                        arrowprops=dict(arrowstyle='->', color='black', lw=2),
                        zorder=1)

    # Add Title at bottom or top
    plt.title("Fig. 2. System Architecture of the Proposed AGAE-MTL Framework", 
              y=-0.05, fontsize=14, family='serif', weight='bold')

    # Save as PNG
    plt.tight_layout()
    plt.savefig('system_architecture_ieee.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("Successfully generated system_architecture_ieee.png")

if __name__ == "__main__":
    create_flowchart()
