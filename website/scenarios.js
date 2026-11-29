// Descriptive metadata; keep in sync with efficient_eval_bench/data/__init__.py.
window.BENCHMARK_SCENARIOS = [
  {
    "key": "base",
    "label": "Base scenario",
    "group": "Reference",
    "description": "16 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 16 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "4 models",
    "label": "4 models",
    "group": "Model count",
    "description": "4 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 4 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "16 models",
    "label": "16 models",
    "group": "Model count",
    "description": "16 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 16 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "64 models",
    "label": "64 models",
    "group": "Model count",
    "description": "64 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 64 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "256 models",
    "label": "256 models",
    "group": "Model count",
    "description": "256 models × 500 items. Continuous scores on [0, 1], with automated metric noise σ = 0.05.",
    "generation": "The generator samples 256 model abilities and 500 item effects, then creates a score for every model–item pair using the base process below. No item-dependent noise, model-dependent noise, or annotator drift is applied."
  },
  {
    "key": "Item heteroscedasticity 1",
    "label": "Item-dependent noise · γ = 1",
    "group": "Heteroscedasticity",
    "description": "Harder items receive more noise. Heteroscedasticity coefficient γ = 1; 16 models, 500 items.",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 1. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Item heteroscedasticity 2",
    "label": "Item-dependent noise · γ = 2",
    "group": "Heteroscedasticity",
    "description": "Harder items receive more noise. Heteroscedasticity coefficient γ = 2; 16 models, 500 items.",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 2. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Item heteroscedasticity 3",
    "label": "Item-dependent noise · γ = 4",
    "group": "Heteroscedasticity",
    "description": "Harder items receive more noise. Heteroscedasticity coefficient γ = 4; 16 models, 500 items.",
    "generation": "16 models × 500 items. Multiply the base score-noise standard deviation by exp(−γ × item effect − γ²/2), with γ = 4. Negative item effects represent harder items, so they receive more noise. This normalization preserves the expected noise multiplier at 1, rather than fixing the average in each finite sample. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 1",
    "label": "Model-dependent noise · γ = 1",
    "group": "Heteroscedasticity",
    "description": "Models with higher latent ability receive more noise. Heteroscedasticity coefficient γ = 1; 16 models, 500 items.",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 1. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 2",
    "label": "Model-dependent noise · γ = 2",
    "group": "Heteroscedasticity",
    "description": "Models with higher latent ability receive more noise. Heteroscedasticity coefficient γ = 2; 16 models, 500 items.",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 2. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Model heteroscedasticity 3",
    "label": "Model-dependent noise · γ = 4",
    "group": "Heteroscedasticity",
    "description": "Models with higher latent ability receive more noise. Heteroscedasticity coefficient γ = 4; 16 models, 500 items.",
    "generation": "16 models × 500 items. Standardize the sampled model abilities to z-scores and multiply base score-noise standard deviation by exp(γ × z), with γ = 4. Divide the multipliers by their mean so their average is 1. Higher-ability models receive more noise. Automated metric noise remains σ = 0.05."
  },
  {
    "key": "Metric noise 0.5",
    "label": "Metric noise · σ = 0.5",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 0.5, compared with 0.05 in the base scenario. Scores are clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 0.5 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Metric noise 1.0",
    "label": "Metric noise · σ = 1.0",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 1.0, compared with 0.05 in the base scenario. Scores are clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 1.0 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Metric noise 2.0",
    "label": "Metric noise · σ = 2.0",
    "group": "Automated metric",
    "description": "Automated metric noise σ = 2.0, compared with 0.05 in the base scenario. Scores are clipped to [0, 1].",
    "generation": "Generate the same 16-model, 500-item true-score matrix as the base scenario. For each model–item pair, add independent zero-mean Gaussian noise with standard deviation 2.0 to its true score, then clip to [0, 1], to obtain the automated metric. This changes metric reliability without changing the true scores."
  },
  {
    "key": "Metric by group",
    "label": "Metric quality varies by group",
    "group": "Automated metric",
    "description": "Items are randomly assigned to two groups with metric noise σ = 0.02 or 0.40.",
    "generation": "Generate base true scores for 16 models × 500 items. Independently assign each item to one of two groups with equal probability. Add zero-mean Gaussian noise with σ = 0.02 in one group and σ = 0.40 in the other to produce automated metric scores, clipped to [0, 1]. The group is available to methods as the item’s domain."
  },
  {
    "key": "Annotator strict 1",
    "label": "Annotator strictness · 0.25",
    "group": "Annotator behaviour",
    "description": "The downward score shift grows from 0 to 0.25 across item order. Evaluation uses the clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Observed annotations equal the clean score minus 0.25 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator strict 2",
    "label": "Annotator strictness · 0.5",
    "group": "Annotator behaviour",
    "description": "The downward score shift grows from 0 to 0.5 across item order. Evaluation uses the clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Observed annotations equal the clean score minus 0.5 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator strict 3",
    "label": "Annotator strictness · 1",
    "group": "Annotator behaviour",
    "description": "The downward score shift grows from 0 to 1 across item order. Evaluation uses the clean scores.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Observed annotations equal the clean score minus 1 × t, plus Gaussian noise with σ = 0.05, clipped to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 1",
    "label": "Annotator inconsistency · 0.5",
    "group": "Annotator behaviour",
    "description": "Annotation noise standard deviation increases by 0.5 across item order, from a starting value of 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Add zero-mean Gaussian annotation noise with σ = 0.05 + 0.5 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 2",
    "label": "Annotator inconsistency · 1",
    "group": "Annotator behaviour",
    "description": "Annotation noise standard deviation increases by 1 across item order, from a starting value of 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Add zero-mean Gaussian annotation noise with σ = 0.05 + 1 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator inconsistency 3",
    "label": "Annotator inconsistency · 2",
    "group": "Annotator behaviour",
    "description": "Annotation noise standard deviation increases by 2 across item order, from a starting value of 0.05.",
    "generation": "Generate base true scores for 16 models × 500 items. At each item, choose one of five annotators for all models. Let t run from 0 on the first item to 1 on the last. Add zero-mean Gaussian annotation noise with σ = 0.05 + 2 × t and clip to [0, 1]. No bias or strictness drift is applied. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 1",
    "label": "Annotator replacement · 5%",
    "group": "Annotator behaviour",
    "description": "At each item, an annotator is replaced with probability 5%. Annotators vary in bias and noise.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five annotators. Each annotator receives a fixed bias drawn from a zero-mean normal distribution with σ = 0.15 and a noise standard deviation drawn uniformly from [0.02, 0.20]. Before each item, replace one random pool member with probability 5%. Choose one pool member to annotate all models for that item; add their bias and independent Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 2",
    "label": "Annotator replacement · 10%",
    "group": "Annotator behaviour",
    "description": "At each item, an annotator is replaced with probability 10%. Annotators vary in bias and noise.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five annotators. Each annotator receives a fixed bias drawn from a zero-mean normal distribution with σ = 0.15 and a noise standard deviation drawn uniformly from [0.02, 0.20]. Before each item, replace one random pool member with probability 10%. Choose one pool member to annotate all models for that item; add their bias and independent Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Annotator replacement 3",
    "label": "Annotator replacement · 20%",
    "group": "Annotator behaviour",
    "description": "At each item, an annotator is replaced with probability 20%. Annotators vary in bias and noise.",
    "generation": "Generate base true scores for 16 models × 500 items and a pool of five annotators. Each annotator receives a fixed bias drawn from a zero-mean normal distribution with σ = 0.15 and a noise standard deviation drawn uniformly from [0.02, 0.20]. Before each item, replace one random pool member with probability 20%. Choose one pool member to annotate all models for that item; add their bias and independent Gaussian noise, then clip to [0, 1]. Automated metrics still use the clean scores."
  },
  {
    "key": "Binary",
    "label": "Binary scores",
    "group": "Score scale",
    "description": "Scores are rounded to 0 or 1. 16 models and 500 items.",
    "generation": "Generate base continuous scores for 16 models × 500 items, then round each to the nearest allowed value: 0 or 1. These rounded values are the ground truth. Automated metrics add Gaussian noise with σ = 0.05 to the rounded scores and clip to [0, 1]; metric scores remain continuous."
  },
  {
    "key": "Likert",
    "label": "Likert scores",
    "group": "Score scale",
    "description": "Scores are rounded to five values: 0, 0.25, 0.5, 0.75, and 1. 16 models and 500 items.",
    "generation": "Generate base continuous scores for 16 models × 500 items, then round each to the nearest allowed value: 0, 0.25, 0.5, 0.75, or 1. These rounded values are the ground truth. Automated metrics add Gaussian noise with σ = 0.05 to the rounded scores and clip to [0, 1]; metric scores remain continuous."
  }
];
