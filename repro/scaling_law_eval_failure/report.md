# Scaling Law IRT Recovery: reproduced

env_ok=True: original grid sweep vs paper §5.3 (rho tol 0.02, R² tol 0.03, gamma3 tol max(5%, 2se)). Max |transcribed - committed grid_summary.csv|: rho_avg_biased_mean 0.0000, rho_irt_biased_mean 0.0000, rho_avg_mcar_mean 0.0000

| quantity | paper | orig | tol | ok |
|---|---|---|---|---|
| min_rho_avg_biased | 0.242 | 0.2424 | 0.020 | True |
| min_rho_avg_mcar | 0.770 | 0.7700 | 0.020 | True |
| min_rho_irt_biased | 0.993 | 0.9927 | 0.020 | True |
| gamma3_biased | 0.199 | 0.1986 | 0.030 | True |
| r2_biased | 0.777 | 0.7772 | 0.030 | True |
| gamma3_mcar | 0.063 | 0.0633 | 0.008 | True |
| r2_mcar | 0.878 | 0.8778 | 0.030 | True |
| power_r2 | 0.587 | 0.5870 | 0.030 | True |

match_component (same biased mask, ours 1PL vs orig 2PL, paired) = True; match_method (own random acquisition vs orig IRT on MCAR mask) = True.
Spearman rho with the true abilities, mean over the 140 cells with S > 0, tol max(0.005, 2 SE over seeds).

| comparison | ours | orig | diff (tol) | ours min cell | orig min cell | max abs cell diff | ok |
|---|---|---|---|---|---|---|---|
| component_biased | 0.9992 | 0.9995 | -0.0003 (0.0050) | 0.9895 | 0.9927 | 0.0065 | True |
| component_mcar | 0.9959 | 0.9980 | -0.0020 (0.0050) | 0.9749 | 0.9774 | 0.0170 | True |
| method | 0.9945 | 0.9980 | -0.0035 (0.0050) | 0.9701 | 0.9774 | 0.0186 | True |

Mean rho by sparsity (over D and seeds):

| S | orig avg biased | orig IRT biased | ours biased mask | orig avg MCAR | orig IRT MCAR | ours MCAR mask | ours native |
|---|---|---|---|---|---|---|---|
| 0.00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.05 | 1.000 | 1.000 | 1.000 | 0.998 | 1.000 | 1.000 | 1.000 |
| 0.10 | 0.998 | 1.000 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 |
| 0.15 | 0.996 | 1.000 | 1.000 | 0.994 | 1.000 | 1.000 | 1.000 |
| 0.20 | 0.991 | 1.000 | 1.000 | 0.989 | 1.000 | 1.000 | 1.000 |
| 0.25 | 0.986 | 1.000 | 1.000 | 0.988 | 1.000 | 0.999 | 0.999 |
| 0.30 | 0.977 | 1.000 | 1.000 | 0.983 | 1.000 | 0.999 | 0.998 |
| 0.35 | 0.957 | 1.000 | 1.000 | 0.977 | 1.000 | 0.999 | 0.998 |
| 0.40 | 0.952 | 1.000 | 1.000 | 0.974 | 0.999 | 0.997 | 0.998 |
| 0.45 | 0.937 | 1.000 | 1.000 | 0.964 | 0.999 | 0.997 | 0.996 |
| 0.50 | 0.925 | 1.000 | 0.999 | 0.956 | 0.999 | 0.996 | 0.995 |
| 0.55 | 0.871 | 1.000 | 0.999 | 0.943 | 0.998 | 0.994 | 0.993 |
| 0.60 | 0.858 | 0.999 | 0.998 | 0.938 | 0.996 | 0.992 | 0.986 |
| 0.65 | 0.826 | 0.998 | 0.998 | 0.916 | 0.992 | 0.986 | 0.982 |
| 0.70 | 0.804 | 0.996 | 0.995 | 0.910 | 0.988 | 0.984 | 0.979 |
