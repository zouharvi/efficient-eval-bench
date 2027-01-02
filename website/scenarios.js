// Descriptive metadata; keep in sync with efficient_eval_bench/data/__init__.py.
window.BENCHMARK_SCENARIOS = [
  {
    "key": "base",
    "label": "Base scenario",
    "shortLabel": "Base scenario",
    "group": "Overview",
    "description": "16 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 16 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "4 models",
    "label": "4 models",
    "shortLabel": "4 models",
    "group": "Model count",
    "description": "4 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 4 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "64 models",
    "label": "64 models",
    "shortLabel": "64 models",
    "group": "Model count",
    "description": "64 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 64 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "256 models",
    "label": "256 models",
    "shortLabel": "256 models",
    "group": "Model count",
    "description": "256 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 256 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "Multitask 2",
    "label": "Multitask, 2 tasks",
    "shortLabel": "Multitask (2)",
    "group": "Multitask",
    "description": "16 models × 500 items across 2 subtasks with per-task specialization at fixed variance.",
    "generation": "16 models × 500 items split evenly across K = 2 tasks. Latent difficulty and zero-centered per-model task specialization are weighted by √(1/K) and √(1 − 1/K) to preserve total score variance; task structure is encoded in item embeddings. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Multitask 4",
    "label": "Multitask, 4 tasks",
    "shortLabel": "Multitask (4)",
    "group": "Multitask",
    "description": "16 models × 500 items across 4 subtasks with per-task specialization at fixed variance.",
    "generation": "16 models × 500 items split evenly across K = 4 tasks. Latent difficulty and zero-centered per-model task specialization are weighted by √(1/K) and √(1 − 1/K) to preserve total score variance; task structure is encoded in item embeddings. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Multitask 8",
    "label": "Multitask, 8 tasks",
    "shortLabel": "Multitask (8)",
    "group": "Multitask",
    "description": "16 models × 500 items across 8 subtasks with per-task specialization at fixed variance.",
    "generation": "16 models × 500 items split evenly across K = 8 tasks. Latent difficulty and zero-centered per-model task specialization are weighted by √(1/K) and √(1 − 1/K) to preserve total score variance; task structure is encoded in item embeddings. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Multitask 16",
    "label": "Multitask, 16 tasks",
    "shortLabel": "Multitask (16)",
    "group": "Multitask",
    "description": "16 models × 500 items across 16 subtasks with per-task specialization at fixed variance.",
    "generation": "16 models × 500 items split evenly across K = 16 tasks. Latent difficulty and zero-centered per-model task specialization are weighted by √(1/K) and √(1 − 1/K) to preserve total score variance; task structure is encoded in item embeddings. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 1",
    "label": "Model-dependent noise, γ = 1",
    "shortLabel": "Model noise γ=1",
    "group": "Model heteroscedasticity",
    "description": "Higher-ability models receive more score noise (γ = 1; 16 models × 500 items).",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 1. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 2",
    "label": "Model-dependent noise, γ = 2",
    "shortLabel": "Model noise γ=2",
    "group": "Model heteroscedasticity",
    "description": "Higher-ability models receive more score noise (γ = 2; 16 models × 500 items).",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 2. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 3",
    "label": "Model-dependent noise, γ = 4",
    "shortLabel": "Model noise γ=4",
    "group": "Model heteroscedasticity",
    "description": "Higher-ability models receive more score noise (γ = 4; 16 models × 500 items).",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 4. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Item heteroscedasticity 1",
    "label": "Item-dependent noise, γ = 1",
    "shortLabel": "Item noise γ=1",
    "group": "Item heteroscedasticity",
    "description": "Harder items receive more score noise (γ = 1; 16 models × 500 items).",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 1. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Item heteroscedasticity 2",
    "label": "Item-dependent noise, γ = 2",
    "shortLabel": "Item noise γ=2",
    "group": "Item heteroscedasticity",
    "description": "Harder items receive more score noise (γ = 2; 16 models × 500 items).",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 2. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Item heteroscedasticity 3",
    "label": "Item-dependent noise, γ = 4",
    "shortLabel": "Item noise γ=4",
    "group": "Item heteroscedasticity",
    "description": "Harder items receive more score noise (γ = 4; 16 models × 500 items).",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 4. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Metric noise 0.5",
    "label": "Metric noise, σ = 0.5",
    "shortLabel": "Metric noise σ=0.5",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 0.5 (vs. 0.05 in the base scenario), clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 0.5 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Metric noise 1.0",
    "label": "Metric noise, σ = 1.0",
    "shortLabel": "Metric noise σ=1.0",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 1.0 (vs. 0.05 in the base scenario), clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 1.0 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Metric noise 2.0",
    "label": "Metric noise, σ = 2.0",
    "shortLabel": "Metric noise σ=2.0",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 2.0 (vs. 0.05 in the base scenario), clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 2.0 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Annotator strict 1",
    "label": "Annotator strictness, 0.25",
    "shortLabel": "Annotator strictness 0.25",
    "group": "Annotator strictness",
    "description": "Downward score shift from 0 to 0.25 across item order; evaluated on clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, draw a pool member; observed annotations equal the clean score minus 0.25 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator strict 2",
    "label": "Annotator strictness, 0.5",
    "shortLabel": "Annotator strictness 0.5",
    "group": "Annotator strictness",
    "description": "Downward score shift from 0 to 0.5 across item order; evaluated on clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, draw a pool member; observed annotations equal the clean score minus 0.5 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator strict 3",
    "label": "Annotator strictness, 1",
    "shortLabel": "Annotator strictness 1",
    "group": "Annotator strictness",
    "description": "Downward score shift from 0 to 1 across item order; evaluated on clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, draw a pool member; observed annotations equal the clean score minus 1 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 1",
    "label": "Annotator inconsistency, 0.5",
    "shortLabel": "Annotator inconsistency 0.5",
    "group": "Annotator inconsistency",
    "description": "Annotation noise σ increases by 0.5 across item order, starting from 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, add zero-mean Gaussian annotation noise with σ = 0.05 + 0.5 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 2",
    "label": "Annotator inconsistency, 1",
    "shortLabel": "Annotator inconsistency 1",
    "group": "Annotator inconsistency",
    "description": "Annotation noise σ increases by 1 across item order, starting from 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, add zero-mean Gaussian annotation noise with σ = 0.05 + 1 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 3",
    "label": "Annotator inconsistency, 2",
    "shortLabel": "Annotator inconsistency 2",
    "group": "Annotator inconsistency",
    "description": "Annotation noise σ increases by 2 across item order, starting from 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five calibrated annotators. Let t run from 0 on the first item to 1 on the last. For each model–item pair, add zero-mean Gaussian annotation noise with σ = 0.05 + 2 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 1",
    "label": "Annotator replacement, 0.5%",
    "shortLabel": "Annotator replacement 0.5%",
    "group": "Annotator replacement",
    "description": "0.5% per-item turnover to uncalibrated annotators (bias σ = 0.25, noise [0.10, 0.40]).",
    "generation": "Generate base true scores for 16 models × 500 items and an initially calibrated pool of five annotators (zero bias, σ = 0.05). Before each item, replace one random pool member with probability 0.5% by an uncalibrated annotator with bias drawn from N(0, 0.25²) and noise standard deviation drawn uniformly from [0.10, 0.40]. Draw a pool member for each model–item pair; add their bias and Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 2",
    "label": "Annotator replacement, 2%",
    "shortLabel": "Annotator replacement 2%",
    "group": "Annotator replacement",
    "description": "2% per-item turnover to uncalibrated annotators (bias σ = 0.25, noise [0.10, 0.40]).",
    "generation": "Generate base true scores for 16 models × 500 items and an initially calibrated pool of five annotators (zero bias, σ = 0.05). Before each item, replace one random pool member with probability 2% by an uncalibrated annotator with bias drawn from N(0, 0.25²) and noise standard deviation drawn uniformly from [0.10, 0.40]. Draw a pool member for each model–item pair; add their bias and Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 3",
    "label": "Annotator replacement, 10%",
    "shortLabel": "Annotator replacement 10%",
    "group": "Annotator replacement",
    "description": "10% per-item turnover to uncalibrated annotators (bias σ = 0.25, noise [0.10, 0.40]).",
    "generation": "Generate base true scores for 16 models × 500 items and an initially calibrated pool of five annotators (zero bias, σ = 0.05). Before each item, replace one random pool member with probability 10% by an uncalibrated annotator with bias drawn from N(0, 0.25²) and noise standard deviation drawn uniformly from [0.10, 0.40]. Draw a pool member for each model–item pair; add their bias and Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  }
];
