# Import dependancies
import numpy as np
import pandas as pd
from sklearn.datasets import  make_classification

# Set random seed for reproducibility
np.random.seed(42)

# Create synthetic geological features
n_samples = 7000
x, y = make_classification(
    n_samples=n_samples,
    n_features=4, # Amplitude, Frequency, Impedance, Porosity
    n_informative=3,
    n_redundant=1,
    n_classes=2, # Oil (1) vs No Oil (0)
    flip_y=0.15, # 15% label noise
    class_sep=1.5 # Moderate separability
)

# Cnvert to dataframe
features = pd.DataFrame(x, columns=['Amplitude', 'Frequency', 'Impedance', 'Synthetic_Porosity'])
features['X'] = np.random.uniform(0, 1000, n_samples) # Easting coordinates
features['Y'] = np.random.uniform(0, 500, n_samples) # Northing coordinates
features['OilPresent'] = y

# Add 5% missing values
missing_mask = np.random.rand(*features.shape) < 0.05
features[missing_mask] = np.nan

# Add sensor noise (Gaussian + spikes)
noise = np.random.normal(0, 0.1, (n_samples, 4))
spikes = (np.random.rand(n_samples, 4) < 0.02) * np.random.uniform(-2, 2, (n_samples, 4))
features.iloc[:, :4] += noise + spikes

# Corrupt 10% of labels (simulating interpretation errors)
label_corrupt = np.random.rand(n_samples) < 0.1
features['OilPresent']  =np.where(label_corrupt, 1 - features['OilPresent'], features['OilPresent'])

# Ensure physical constraints
features['Synthetic_Porosity'] = np.clip(features['Synthetic_Porosity'], 0.05, 0.4)
features['Impedance'] = np.abs(features['Impedance'] * 6000 + 6000)

# Create a synthetic channel sand (high porosity/oil zones)
channel_mask = (features['X'] > 300) & (features['X'] < 700) & (features['Y'] > 200) & (features['Y'] < 300)
features.loc[channel_mask, 'Synthetic_Porosity'] *= 1.3
features.loc[channel_mask, 'Amplitude'] += 0.4
features.loc[channel_mask, 'OilPresent'] = 1 # Force oil in channel

# Add random shale zones (low porosity)
shale_mask = np.random.rand(n_samples) < 0.2
features.loc[shale_mask, ['Synthetic_Porosity', 'Amplitude']] *= 0.7
features.loc[shale_mask, 'OilPresent'] = 0

features.to_csv('seismic_data.csv', index=False)