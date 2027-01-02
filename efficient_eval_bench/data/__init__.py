import functools
from collections.abc import Callable
from dataclasses import dataclass

from efficient_eval_bench.methods import Data


@dataclass(frozen=True)
class AnnotatorDrift:
    """Simulates human annotation that changes over (annotation) time.

    Items are annotated in dataset order, so item index i corresponds to time t = i / (items - 1) in [0, 1].
    Each (model, item) evaluation is scored by an annotator drawn from the current pool.
    Initial annotators start calibrated (zero bias, noise 0.05); when `replacement_rate > 0`, replacements draw fresh uncalibrated annotators with `bias_scale` and `noise_range`.
    The observed score is clip(true + annotator_bias - strictness_drift * t + N(0, noise_sd(t)), 0, 1),
    where noise_sd(t) = annotator_noise + inconsistency_drift * t.

    The clean (pre-annotation) score is kept as ground truth in `scores_true`.
    """

    n_annotators: int = 5
    # sd of the per-annotator constant bias (drawn when the annotator joins the pool)
    bias_scale: float = 0.0
    # per-annotation noise sd at t=0 (per-annotator, drawn uniformly from this range)
    noise_range: tuple[float, float] = (0.05, 0.05)
    # total downward shift of observed scores from first to last item (annotators get stricter)
    strictness_drift: float = 0.0
    # total increase in noise sd from first to last item (annotators get less consistent)
    inconsistency_drift: float = 0.0
    # probability, per item, that a random annotator in the pool is replaced by a fresh one
    replacement_rate: float = 0.0


def load_data_synth(
    seed=0,
    models=16,
    items=500,
    model_heterosced: float = 0.0,
    item_heterosced: float = 0.0,
    embedding_dim=64,
    metric_noise: float = 0.05,
    annotator_drift: AnnotatorDrift | None = None,
    n_tasks: int = 1,
    task_std: float = 1.0,
) -> Data:
    """
    Synthetic scenario generator. With default arguments the output is identical to the original generator.

    - model_heterosced: model-dependent noise. Noise sd is multiplied by exp(gamma * z) where z is the
      standardized model latent ability, normalized so that the average multiplier is 1. 0 turns it off;
      negative values reverse the direction.
    - item_heterosced: item-dependent noise. Noise sd is multiplied by exp(gamma * difficulty) where
      difficulty = -item_latent, normalized so that the average multiplier is 1. 0 turns it off.
    - metric_noise: sd of the automated metric's noise around the true score (metric reliability).
    - annotator_drift: corrupts the observed human scores with time-varying annotator behaviour,
      see AnnotatorDrift. Ground truth is stored in `scores_true`.
    - n_tasks: number of discrete tasks K (1 = single-task base scenario). For K > 1, items are split
      across K tasks and unit-variance difficulty/specialization is split variance-preservingly into
      sqrt(1/K) * d_x + sqrt(1 - 1/K) * delta_{m, g_x}, keeping total score variance identical to base.
    """
    import numpy as np

    random = np.random.RandomState(seed)
    # separate streams so that the new options do not change the base data
    random_annot = np.random.RandomState(seed + 2_000)
    random_emb = np.random.RandomState(seed + 3_000)

    models_latent = np.clip(random.normal(loc=0.70, scale=0.25, size=models), 0, 1)
    items_latent = random.normal(loc=0, scale=1, size=items)

    model_latent_mean = np.mean(models_latent)
    model_latent_std = np.std(models_latent)
    models_z = (models_latent - model_latent_mean) / model_latent_std if model_latent_std > 0 else np.zeros_like(models_latent)
    models_noise_mult = np.exp(model_heterosced * models_z)
    models_noise_mult /= np.mean(models_noise_mult)

    # item-dependent noise multiplier, harder items (lower latent) are noisier
    # E[exp(g*Z)] = exp(g^2/2) for Z~N(0,1), so normalize to keep the average noise level comparable
    items_noise_mult = np.exp(-item_heterosced * items_latent - item_heterosced**2 / 2)

    if n_tasks > 1:
        random_tasks = np.random.RandomState(seed + 4_000)
        w_shared = float(np.sqrt(1.0 / n_tasks))
        w_task = float(np.sqrt(1.0 - 1.0 / n_tasks))
        task_offsets = random_tasks.normal(loc=0.0, scale=task_std, size=(models, n_tasks))
        task_offsets = (task_offsets - np.mean(task_offsets, axis=1, keepdims=True)) * np.sqrt(n_tasks / (n_tasks - 1))
        items_task = random_tasks.permutation(np.arange(items) % n_tasks)
    else:
        random_tasks = None
        w_shared = 1.0
        w_task = 0.0
        task_offsets = None
        items_task = None

    # Item-intrinsic embeddings from item easiness d_x, optional task structure, and semantic features u_x ~ N(0, I)
    latent_emb_dim = 8
    item_features = random_emb.normal(size=(items, latent_emb_dim))
    item_features[:, 0] = w_shared * items_latent if n_tasks > 1 else items_latent
    if items_task is not None and random_tasks is not None:
        task_protos = random_tasks.normal(size=(n_tasks, latent_emb_dim - 1))
        item_features[:, 1:] = task_protos[items_task] + 0.25 * item_features[:, 1:]
    W_emb = random_emb.normal(size=(latent_emb_dim, embedding_dim))
    item_embs = item_features @ W_emb + random_emb.normal(scale=0.05, size=(items, embedding_dim))
    item_embs /= np.maximum(np.linalg.norm(item_embs, axis=1, keepdims=True), 1e-12)

    if annotator_drift is not None:
        n_annotators_total = [0]

        def _new_annotator(calibrated: bool = False):
            n_annotators_total[0] += 1
            if calibrated:
                return (0.0, 0.05, n_annotators_total[0] - 1)
            return (random_annot.normal(0, annotator_drift.bias_scale), random_annot.uniform(*annotator_drift.noise_range), n_annotators_total[0] - 1)

        start_calibrated = annotator_drift.replacement_rate > 0
        annotators = [_new_annotator(calibrated=start_calibrated) for _ in range(annotator_drift.n_annotators)]

    data_out: Data = []
    for item_i, item_latent in enumerate(items_latent):
        scores_dict = {}
        scores_true_dict = {}
        scores_metric_dict = {}

        if annotator_drift is not None:
            assert annotators # type: ignore
            assert _new_annotator # type: ignore

            t = item_i / max(1, items - 1)
            if random_annot.rand() < annotator_drift.replacement_rate:
                annotators[random_annot.randint(len(annotators))] = _new_annotator(calibrated=False)

        first_annot_id = 0
        for model_i, model_latent in enumerate(models_latent):
            error = random.normal(loc=0, scale=model_latent_mean * models_noise_mult[model_i] * items_noise_mult[item_i])
            if task_offsets is not None and items_task is not None:
                eff_latent = float(model_latent + w_task * task_offsets[model_i, items_task[item_i]] + w_shared * item_latent)
                score = float(np.clip(eff_latent + error, 0, 1))
            else:
                score = float(np.clip(model_latent + item_latent + error, 0, 1))
            model_name = f"model_{model_i + 1}"
            scores_true_dict[model_name] = score
            scores_metric_dict[model_name] = {"metric": float(np.clip(score + random.normal(loc=0, scale=metric_noise), 0, 1))}

            if annotator_drift is not None:
                annot_bias, annot_base_noise, annot_id = annotators[random_annot.randint(len(annotators))]
                if model_i == 0:
                    first_annot_id = annot_id
                annot_shift = annot_bias - annotator_drift.strictness_drift * t  # type: ignore
                annot_noise = annot_base_noise + annotator_drift.inconsistency_drift * t  # type: ignore
                score_obs = float(np.clip(score + annot_shift + random_annot.normal(0, annot_noise), 0, 1))
                scores_dict[model_name] = score_obs
            else:
                scores_dict[model_name] = score

        emb = item_embs[item_i].tolist()

        item_out = {
            "scores": scores_dict,
            "scores_metrics": scores_metric_dict,
            "cost": 1,
            "embedding": emb,
        }
        if annotator_drift is not None:
            item_out["scores_true"] = scores_true_dict
            item_out["annotator"] = first_annot_id  # type: ignore
        data_out.append(item_out)  # type: ignore
    return data_out


load_data_base: Callable[..., Data] = functools.partial(load_data_synth)
load_data_4models: Callable[..., Data] = functools.partial(load_data_synth, models=4, model_heterosced=0.0)
load_data_64models: Callable[..., Data] = functools.partial(load_data_synth, models=64, model_heterosced=0.0)
load_data_256models: Callable[..., Data] = functools.partial(load_data_synth, models=256, model_heterosced=0.0)

# item-dependent heteroscedasticity: harder items are noisier
load_data_item_hetero1: Callable[..., Data] = functools.partial(load_data_synth, item_heterosced=1.0)
load_data_item_hetero2: Callable[..., Data] = functools.partial(load_data_synth, item_heterosced=2.0)
load_data_item_hetero3: Callable[..., Data] = functools.partial(load_data_synth, item_heterosced=4.0)

# model-dependent heteroscedasticity: better models are noisier
load_data_model_hetero1: Callable[..., Data] = functools.partial(load_data_synth, model_heterosced=1.0)
load_data_model_hetero2: Callable[..., Data] = functools.partial(load_data_synth, model_heterosced=2.0)
load_data_model_hetero3: Callable[..., Data] = functools.partial(load_data_synth, model_heterosced=4.0)

# automated metric reliability: increasingly noisy metric (default is 0.05)
load_data_metric_noise1: Callable[..., Data] = functools.partial(load_data_synth, metric_noise=0.5)
load_data_metric_noise2: Callable[..., Data] = functools.partial(load_data_synth, metric_noise=1.0)
load_data_metric_noise3: Callable[..., Data] = functools.partial(load_data_synth, metric_noise=2.0)

# annotator drift
load_data_annot_strict1: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(strictness_drift=0.25)
)
load_data_annot_strict2: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(strictness_drift=0.5)
)
load_data_annot_strict3: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(strictness_drift=1.0)
)       
load_data_annot_inconsistency1: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(inconsistency_drift=0.5)
)
load_data_annot_inconsistency2: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(inconsistency_drift=1.0)
)
load_data_annot_inconsistency3: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(inconsistency_drift=2.0)
)
load_data_annot_replacement1: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(bias_scale=0.25, noise_range=(0.10, 0.40), replacement_rate=0.005)
)
load_data_annot_replacement2: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(bias_scale=0.25, noise_range=(0.10, 0.40), replacement_rate=0.02)
)
load_data_annot_replacement3: Callable[..., Data] = functools.partial(
    load_data_synth, annotator_drift=AnnotatorDrift(bias_scale=0.25, noise_range=(0.10, 0.40), replacement_rate=0.10)
)

# multitask specialization across K tasks (K=1 is base)
load_data_multitask2: Callable[..., Data] = functools.partial(load_data_synth, n_tasks=2)
load_data_multitask4: Callable[..., Data] = functools.partial(load_data_synth, n_tasks=4)
load_data_multitask8: Callable[..., Data] = functools.partial(load_data_synth, n_tasks=8)
load_data_multitask16: Callable[..., Data] = functools.partial(load_data_synth, n_tasks=16)


_DATA: dict[str, Callable[..., Data]] = {
    "base": load_data_base,
    "4 models": load_data_4models,
    "64 models": load_data_64models,
    "256 models": load_data_256models,
    "Multitask 2": load_data_multitask2,
    "Multitask 4": load_data_multitask4,
    "Multitask 8": load_data_multitask8,
    "Multitask 16": load_data_multitask16,
    "Model heteroscedasticity 1": load_data_model_hetero1,
    "Model heteroscedasticity 2": load_data_model_hetero2,
    "Model heteroscedasticity 3": load_data_model_hetero3,
    "Item heteroscedasticity 1": load_data_item_hetero1,
    "Item heteroscedasticity 2": load_data_item_hetero2,
    "Item heteroscedasticity 3": load_data_item_hetero3,
    "Metric noise 0.5": load_data_metric_noise1,
    "Metric noise 1.0": load_data_metric_noise2,
    "Metric noise 2.0": load_data_metric_noise3,
    "Annotator strict 1": load_data_annot_strict1,
    "Annotator strict 2": load_data_annot_strict2,
    "Annotator strict 3": load_data_annot_strict3,
    "Annotator inconsistency 1": load_data_annot_inconsistency1,
    "Annotator inconsistency 2": load_data_annot_inconsistency2,
    "Annotator inconsistency 3": load_data_annot_inconsistency3,
    "Annotator replacement 1": load_data_annot_replacement1,
    "Annotator replacement 2": load_data_annot_replacement2,
    "Annotator replacement 3": load_data_annot_replacement3,
}


def get_data_dict_all(seed: int = 0) -> dict[str, Data]:
    return {k: v(seed=seed) for k, v in _DATA.items()}


def shuffle_items(data: Data, seed: int) -> Data:
    import numpy as np

    rng = np.random.default_rng(seed)
    return [data[i] for i in rng.permutation(len(data))]
