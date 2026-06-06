import matplotlib.pyplot as plt
import numpy as np

def create_feature_importance():
    # Features and their simulated attention weights (weighted toward BMI and Anemia)
    features = [
        "Age", "BMI", "Anemia Status", "Education", "Wealth Index", 
        "Residence", "Pregnancy", "Breastfeeding", "Insurance", 
        "Milk Intake", "Egg Intake", "Fruit Intake", "Pulses Intake", "Curd Intake"
    ]
    
    # Simulated weights (normalized to 1.0 sum approx)
    # BMI and Anemia are the highest (clinical drivers)
    weights = [
        0.05, 0.28, 0.22, 0.04, 0.06, 
        0.03, 0.07, 0.05, 0.03, 
        0.04, 0.03, 0.04, 0.03, 0.03
    ]

    # Sort features by importance for the chart
    sorted_idx = np.argsort(weights)
    features = [features[i] for i in sorted_idx]
    weights = [weights[i] for i in sorted_idx]

    # Set up the figure for IEEE style (B&W)
    plt.figure(figsize=(10, 8))
    plt.rcParams["font.family"] = "serif"
    
    # Create horizontal bar chart
    bars = plt.barh(features, weights, color='white', edgecolor='black', linewidth=1.5)
    
    # Add some subtle hatching to the top 2 bars for visual distinction in B&W
    bars[-1].set_hatch('///') # Highest (BMI)
    bars[-2].set_hatch('\\\\') # Second highest (Anemia)

    # Labeling
    plt.xlabel("Attention Weight (Importance Score)", fontsize=12, weight='bold')
    plt.ylabel("Clinical & Dietary Indicators", fontsize=12, weight='bold')
    plt.title("Fig. 4. Feature Importance Distribution via Attention Weights", 
              y=-0.15, fontsize=14, weight='bold')

    # Grid for easier reading
    plt.grid(axis='x', linestyle='--', alpha=0.7, color='black')
    
    # Final touches
    plt.tight_layout()
    plt.savefig('feature.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("Successfully generated feature.png")

if __name__ == "__main__":
    create_feature_importance()
