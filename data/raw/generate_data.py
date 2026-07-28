import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 40000

print('Generating 40,000 rows of Realistic Nuclear Telemetry with Sensor Noise...')

# Baseline Normal Operating Data
core_temp = np.random.normal(loc=315, scale=12, size=n_samples)
coolant_press = np.random.normal(loc=150, scale=8, size=n_samples)
coolant_flow = np.random.normal(loc=5000, scale=250, size=n_samples)
vibration = np.random.normal(loc=15, scale=4, size=n_samples)
radiation = np.random.normal(loc=0.02, scale=0.01, size=n_samples)
neutron_flux = np.random.normal(loc=90, scale=5, size=n_samples)

status = np.zeros(n_samples, dtype=int)

for i in range(n_samples):
    rand_val = np.random.rand()
    
    # Warning scenario (~12% chance) - Overlapping boundaries & noise
    if rand_val < 0.12:
        core_temp[i] += np.random.normal(18, 10)
        coolant_press[i] += np.random.normal(10, 8)
        vibration[i] += np.random.normal(8, 5)
        radiation[i] += np.random.normal(0.015, 0.008)
        status[i] = 1
        
    # Critical Meltdown scenario (~5% chance) - High variance
    elif rand_val < 0.17:
        core_temp[i] += np.random.normal(45, 18)
        coolant_press[i] -= np.random.normal(25, 12)
        coolant_flow[i] -= np.random.normal(1200, 500)
        radiation[i] += np.random.normal(0.15, 0.08)
        vibration[i] += np.random.normal(18, 8)
        status[i] = 2

# Add random sensor noise/spikes (~2% of data) to simulate hardware drift
noise_idx = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
core_temp[noise_idx] += np.random.normal(0, 15, size=len(noise_idx))
radiation[noise_idx] += np.random.uniform(0, 0.05, size=len(noise_idx))

df = pd.DataFrame({
    'core_temperature': np.round(core_temp, 2),
    'coolant_pressure': np.round(coolant_press, 2),
    'coolant_flow_rate': np.round(coolant_flow, 2),
    'vibration_frequency': np.round(vibration, 2),
    'radiation_level': np.round(np.maximum(0.001, radiation), 4),
    'neutron_flux': np.round(neutron_flux, 2),
    'target_status': status
})

output_path = 'data/raw/nuclear_sensors_40k.csv'
df.to_csv(output_path, index=False)
print(f'Dataset updated! Shape: {df.shape}')
