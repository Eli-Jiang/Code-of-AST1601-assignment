import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def process_and_save_analysis(csv_filename, txt_filename="analysis.txt"):
    # Load data skipping the header row
    data = np.genfromtxt(csv_filename, delimiter=',', skip_header=1)
    L = data[:, 1]
    d = data[:, 2]

    slope, intercept, r_value, p_value, std_err = stats.linregress(L, d)
    
    alpha_deg = np.degrees(np.arctan(slope))
    r_sq = r_value**2
    ref_val = 0.533
    rel_err = abs(alpha_deg - ref_val) / ref_val * 100

    with open(txt_filename, mode='w') as f:
        f.write("=== Solar Angular Diameter Analysis ===\n")
        f.write(f"File: {csv_filename}\n")
        f.write(f"Samples: {len(L)}\n")
        f.write(f"Equation: d = {slope:.6f} * L + {intercept:.6f}\n")
        f.write(f"R-squared: {r_sq:.6f}\n")
        f.write(f"Measured Alpha: {alpha_deg:.4f} deg\n")
        f.write(f"Relative Error: {rel_err:.3f}%\n")
        f.write(f"Std Error: {std_err:.6f}\n")

    plt.figure(figsize=(10, 6))
    plt.scatter(L, d, color='tab:red', label='Experimental Data', zorder=3)
    plt.plot(L, slope * L + intercept, color='tab:blue', label='Linear Fit')
    plt.title('Sun Angular Diameter Measurement')
    plt.xlabel('L (mm)')
    plt.ylabel('d (mm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    process_and_save_analysis("data.csv")