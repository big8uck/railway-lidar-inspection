# Step 3: feature sanity checks

Train split only. Sample: up to 60,000 points per class (Ground 60,000, Vegetation 60,000, Rail 60,000, Poles 60,000, Wires 60,000, Signalling 14,106, Fence 12,738, Installation 19,275).

Figures: `results/figures/feature_boxplots_train.png`, `results/figures/topdown_sncf_05.png`

## Median feature value per class

| feature | Ground | Vegetation | Rail | Poles | Wires | Signalling | Fence | Installation |
|---|---|---|---|---|---|---|---|---|
| linearity_0.10 | 0.288 | 0.441 | 0.421 | 0.495 | 0.886 | 0.380 | 0.826 | 0.264 |
| planarity_0.10 | 0.557 | 0.274 | 0.320 | 0.309 | 0.084 | 0.400 | 0.129 | 0.693 |
| sphericity_0.10 | 0.087 | 0.236 | 0.219 | 0.129 | 0.014 | 0.138 | 0.029 | 0.016 |
| verticality_0.10 | 0.039 | 0.507 | 0.467 | 0.852 | 0.484 | 0.882 | 0.323 | 0.972 |
| n_neighbours_0.10 | 19.000 | 9.000 | 18.000 | 17.000 | 9.000 | 18.000 | 12.000 | 17.000 |
| linearity_0.25 | 0.138 | 0.350 | 0.442 | 0.601 | 0.679 | 0.361 | 0.553 | 0.152 |
| planarity_0.25 | 0.773 | 0.266 | 0.291 | 0.211 | 0.284 | 0.386 | 0.374 | 0.800 |
| sphericity_0.25 | 0.058 | 0.334 | 0.260 | 0.172 | 0.008 | 0.189 | 0.021 | 0.016 |
| verticality_0.25 | 0.016 | 0.524 | 0.053 | 0.914 | 0.947 | 0.892 | 0.969 | 0.982 |
| n_neighbours_0.25 | 135.000 | 73.000 | 137.000 | 102.000 | 33.000 | 132.000 | 47.000 | 111.000 |
| linearity_0.50 | 0.134 | 0.258 | 0.268 | 0.687 | 0.748 | 0.428 | 0.442 | 0.214 |
| planarity_0.50 | 0.798 | 0.262 | 0.655 | 0.204 | 0.205 | 0.310 | 0.447 | 0.651 |
| sphericity_0.50 | 0.051 | 0.424 | 0.069 | 0.099 | 0.002 | 0.230 | 0.010 | 0.105 |
| verticality_0.50 | 0.007 | 0.557 | 0.001 | 0.970 | 0.940 | 0.860 | 0.977 | 0.886 |
| n_neighbours_0.50 | 568.000 | 398.000 | 559.000 | 328.000 | 88.000 | 551.000 | 164.000 | 476.000 |
| height_above_ground | 0.070 | 3.504 | 0.165 | 6.553 | 6.184 | 3.778 | 0.822 | 1.277 |
| z_range_0.50 | 0.267 | 0.882 | 0.245 | 0.912 | 0.229 | 0.908 | 0.661 | 0.863 |
| red | 0.185 | 0.216 | 0.188 | 0.200 | 0.316 | 0.219 | 0.210 | 0.167 |
| green | 0.200 | 0.271 | 0.227 | 0.251 | 0.444 | 0.245 | 0.231 | 0.192 |
| blue | 0.163 | 0.188 | 0.229 | 0.225 | 0.489 | 0.207 | 0.198 | 0.176 |
| intensity | 9.000 | 12.000 | 4.500 | 9.333 | 9.000 | 10.926 | 12.500 | 18.000 |

## One-vs-rest AUC per feature

0.5 = the feature alone does not separate this class from the rest; near 1 = the class has high values; near 0 = the class has low values.

| feature | Ground | Vegetation | Rail | Poles | Wires | Signalling | Fence | Installation |
|---|---|---|---|---|---|---|---|---|
| linearity_0.10 | 0.24 | 0.45 | 0.41 | 0.51 | 0.93 | 0.41 | 0.81 | 0.25 |
| planarity_0.10 | 0.76 | 0.46 | 0.52 | 0.51 | 0.14 | 0.60 | 0.26 | 0.85 |
| sphericity_0.10 | 0.52 | 0.72 | 0.73 | 0.55 | 0.12 | 0.53 | 0.27 | 0.23 |
| verticality_0.10 | 0.16 | 0.53 | 0.51 | 0.68 | 0.47 | 0.71 | 0.49 | 0.76 |
| n_neighbours_0.10 | 0.70 | 0.25 | 0.67 | 0.62 | 0.21 | 0.65 | 0.38 | 0.62 |
| linearity_0.25 | 0.12 | 0.42 | 0.52 | 0.70 | 0.81 | 0.45 | 0.65 | 0.23 |
| planarity_0.25 | 0.90 | 0.40 | 0.43 | 0.30 | 0.35 | 0.55 | 0.48 | 0.83 |
| sphericity_0.25 | 0.40 | 0.83 | 0.75 | 0.58 | 0.08 | 0.56 | 0.26 | 0.27 |
| verticality_0.25 | 0.10 | 0.52 | 0.24 | 0.69 | 0.74 | 0.68 | 0.75 | 0.76 |
| n_neighbours_0.25 | 0.75 | 0.40 | 0.75 | 0.51 | 0.08 | 0.67 | 0.24 | 0.56 |
| linearity_0.50 | 0.15 | 0.37 | 0.37 | 0.79 | 0.84 | 0.55 | 0.58 | 0.33 |
| planarity_0.50 | 0.89 | 0.30 | 0.76 | 0.24 | 0.26 | 0.39 | 0.51 | 0.71 |
| sphericity_0.50 | 0.41 | 0.96 | 0.46 | 0.56 | 0.10 | 0.70 | 0.31 | 0.50 |
| verticality_0.50 | 0.20 | 0.54 | 0.05 | 0.81 | 0.71 | 0.67 | 0.82 | 0.68 |
| n_neighbours_0.50 | 0.76 | 0.53 | 0.76 | 0.39 | 0.04 | 0.68 | 0.26 | 0.55 |
| height_above_ground | 0.06 | 0.64 | 0.18 | 0.81 | 0.84 | 0.57 | 0.42 | 0.44 |
| z_range_0.50 | 0.28 | 0.82 | 0.20 | 0.79 | 0.23 | 0.80 | 0.59 | 0.70 |
| red | 0.41 | 0.51 | 0.40 | 0.47 | 0.71 | 0.53 | 0.55 | 0.44 |
| green | 0.36 | 0.54 | 0.38 | 0.48 | 0.76 | 0.50 | 0.52 | 0.43 |
| blue | 0.34 | 0.43 | 0.43 | 0.51 | 0.80 | 0.49 | 0.51 | 0.46 |
| intensity | 0.57 | 0.57 | 0.17 | 0.56 | 0.49 | 0.58 | 0.62 | 0.73 |

## Runtime and peak memory per file

Each file runs in its own process; peak memory is that process's maximum resident size.

| step | split | file | points | seconds | peak_mem_mb | npz_mb |
|---|---|---|---|---|---|---|
| preprocess | train | sncf_05 | 5,947,430 | 21.34 | 1,581.81 | 85.13 |
| preprocess | train | sncf_06 | 7,249,559 | 24.31 | 1,612.19 | 101.85 |
| preprocess | train | sncf_10 | 4,771,150 | 15.86 | 1,444.84 | 66.51 |
| preprocess | validation | sncf_09 | 5,478,322 | 16.77 | 1,658.27 | 75.93 |
| preprocess | validation | sncf_11 | 5,014,797 | 16.42 | 1,468.96 | 69.95 |
| preprocess | test | sncf_04 | 5,197,212 | 17.01 | 1,609.30 | 73.87 |
| preprocess | test | sncf_08 | 5,103,132 | 19.39 | 1,402.03 | 72.03 |
| features | train | sncf_05 | 5,947,430 | 298.25 | 1,420.84 | 462.70 |
| features | train | sncf_06 | 7,249,559 | 525.87 | 1,661.70 | 556.64 |
| features | train | sncf_10 | 4,771,150 | 359.73 | 1,728.84 | 372.37 |
| features | validation | sncf_09 | 5,478,322 | 374.01 | 2,258.99 | 422.06 |
| features | validation | sncf_11 | 5,014,797 | 419.95 | 1,758.18 | 391.28 |
| features | test | sncf_04 | 5,197,212 | 345.14 | 2,119.25 | 405.31 |
| features | test | sncf_08 | 5,103,132 | 329.93 | 2,012.46 | 398.58 |

Total seconds per step: features 2653, preprocess 131
