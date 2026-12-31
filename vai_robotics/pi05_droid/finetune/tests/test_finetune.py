"""Setups, data checks, model lookup, resuming and RETAIN merging, without a GPU or the public checkpoint."""

import dataclasses
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from vai_robotics.pi05_droid import models
from vai_robotics.pi05_droid.finetune import merge as merging
from vai_robotics.pi05_droid.finetune.__main__ import parse_args
from vai_robotics.pi05_droid.finetune.data import robot_settings, sampling_weights
from vai_robotics.pi05_droid.finetune.evaluate import compare_actions
from vai_robotics.pi05_droid.finetune.merge import lora_change, merge_params, part
from vai_robotics.pi05_droid.finetune.setup import SETUPS, Setup, names
from vai_robotics.pi05_droid.ur5e.kinematics import PANDA_RESET


LANGUAGE, EXPERT = "PaliGemma/llm/layers/attn/q_einsum/w", "PaliGemma/llm/layers/attn/q_einsum_1/w"
VISION, OUTPUT = "PaliGemma/img/head/kernel", "action_out_proj/kernel"


class SetupTest(unittest.TestCase):
    def test_all_setups_load_and_differ_only_where_intended(self):
        setups = {name: Setup.load(name) for name in names()}
        self.assertEqual({name: s.trains for name, s in setups.items()}, {
            "full": "all", "full_co": "all", "lora": "lora", "lora_language": "lora_language",
            "lora_language_co": "lora_language", "no_language": "no_language"})
        for name, setup in setups.items():
            same = {k: v for k, v in setup.record().items() if k != "trains"}
            other = setups["full_co" if name.endswith("_co") else "full"].record()
            self.assertEqual(same, {k: v for k, v in other.items() if k != "trains"})

    def test_missing_unknown_and_invalid_values_are_refused(self):
        text = (SETUPS / "lora.toml").read_text()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "own.toml"
            for bad in (text.replace("seed = 42", ""), text + "\nextra = 1", text.replace('"lora"', '"other"'),
                        text.replace("\nsteps = 1500", "\nsteps = 1.5"), text.replace("= 1.0", "= 1.5")):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    Setup.load(path)
            path.write_text(text)
            self.assertEqual(Setup.load(path), Setup.load("lora"))
        with self.assertRaisesRegex(ValueError, "Available"):
            Setup.load("nothing")

    def test_frozen_weights(self):
        def frozen(trains):
            pattern = models.TRAINS[trains].frozen
            lora = LANGUAGE.replace("/w", "/lora_a"), EXPERT.replace("/w", "/lora_a")
            return [bool(re.fullmatch(pattern, path)) for path in (LANGUAGE, EXPERT, VISION, OUTPUT, *lora)]

        self.assertEqual(frozen("lora"), [True, True, False, False, False, False])
        self.assertEqual(frozen("lora_language"), [True, False, False, False, False, False])
        self.assertEqual(frozen("no_language"), [True, False, False, False, True, False])


@unittest.skipUnless(find_spec("openpi"), "requires the local dependency group")
class LossTest(unittest.TestCase):
    def test_mean_over_all_dimensions_is_openpis_loss(self):
        import jax
        from openpi.models.pi0_config import Pi0Config
        from vai_robotics.pi05_droid.finetune.train import squared_errors

        config = Pi0Config(pi05=True, action_horizon=15, max_token_len=8, paligemma_variant="dummy",
                           action_expert_variant="dummy")
        model = config.create(jax.random.key(0))
        observation, actions = config.fake_obs(2), config.fake_act(2)
        for train in (False, True):
            errors = squared_errors(model, jax.random.key(1), observation, actions, train=train)
            self.assertEqual(errors.shape, (2, 15, 32))
            expected = model.compute_loss(jax.random.key(1), observation, actions, train=train)
            np.testing.assert_allclose(errors.mean(-1), expected, rtol=1e-4)


class DataTest(unittest.TestCase):
    def test_share_of_task_frames_is_independent_of_dataset_sizes(self):
        weights = sampling_weights(10, 1000, .8)
        self.assertAlmostEqual(weights[:10].sum(), .8)
        self.assertAlmostEqual(weights.sum(), 1.)
        for frames, share in ((0, .8), (1000, 1.)):
            with self.assertRaisesRegex(ValueError, "pretrain-data"):
                sampling_weights(10, frames, share)

    def test_datasets_for_different_robot_setups_are_not_mixed(self):
        def data(offset):
            result = unittest.mock.Mock()
            result.settings = {"yaw_deg": 180., "fingertip_offset_mm": offset, "source": "x"}
            return result

        self.assertEqual(robot_settings([data(80), data(80)]), {"yaw_deg": 180., "fingertip_offset_mm": 80})
        with self.assertRaisesRegex(ValueError, "different robot setups"):
            robot_settings([data(80), data(0)])

    def test_action_comparison(self):
        still, moving = np.zeros((15, 8)), np.zeros((15, 8))
        moving[:, 1], moving[4:, 7] = .5, 1.
        self.assertEqual(compare_actions(PANDA_RESET, moving, moving, 8)[0], 0.)
        error, travel, gripper = compare_actions(PANDA_RESET, still, moving, 8)
        self.assertGreater(travel, 10.)
        self.assertAlmostEqual(error, travel)
        self.assertEqual(gripper, .5)


class MergeTest(unittest.TestCase):
    def test_parts(self):
        self.assertEqual([part(path) for path in (VISION, LANGUAGE, EXPERT, OUTPUT)],
                         ["vision", "language", "action", "action"])
        self.assertEqual(part("PaliGemma/img/Transformer/encoderblock/LayerNorm_1/scale"), "vision")
        self.assertEqual(part("PaliGemma/llm/embedder/input_embedding"), "language")
        self.assertEqual(part("PaliGemma/llm/layers/mlp_1/linear"), "action")

    def test_alpha_weights_the_finetuned_model_for_each_part(self):
        base = {path: np.zeros((2, 2), np.float32) for path in (VISION, LANGUAGE, EXPERT)}
        merged = merge_params(dict(base), {path: np.ones((2, 2)) for path in base},
                              {"vision": 1., "language": .25, "action": .5})
        self.assertEqual([merged[path][0, 0] for path in (VISION, LANGUAGE, EXPERT)], [1., .25, .5])

    def test_fixed_weights_come_from_the_base_and_lora_is_scaled(self):
        rng = np.random.default_rng(0)
        other = "PaliGemma/llm/final_norm/scale"
        base = {LANGUAGE: rng.normal(size=(2, 6, 4)).astype(np.float32), other: np.float32([1.00001, 2.00001])}
        a, b = rng.normal(size=(2, 6, 3)), rng.normal(size=(2, 3, 4))
        lora = {LANGUAGE.replace("/w", "/lora_a"): a, LANGUAGE.replace("/w", "/lora_b"): b}
        alphas = dict.fromkeys(merging.PARTS, .5)
        merged = merge_params(dict(base), dict(lora), alphas, models.TRAINS["lora_language"].frozen)
        np.testing.assert_allclose(merged[LANGUAGE], base[LANGUAGE] + .5 * a @ b, rtol=1e-5)
        np.testing.assert_array_equal(merged[other], base[other])
        for trained, frozen, message in ((lora, None, "missing"), ({"new": a} | lora, ".*llm.*", "other weights")):
            with self.assertRaisesRegex(ValueError, message):
                merge_params(dict(base), dict(trained), alphas, frozen)

    @unittest.skipUnless(find_spec("openpi"), "requires the local dependency group")
    def test_folded_lora_gives_the_same_layer_outputs_as_openpi(self):
        import jax
        import jax.numpy as jnp
        from openpi.models import lora

        config = lora.LoRAConfig(rank=3, alpha=3., init_fn=jax.nn.initializers.normal(.5))
        rng = np.random.default_rng(0)
        for name, equation, shape, inputs in (
                ("q_einsum", "BTD,NDH->BTNH", (4, 6, 5), (2, 3, 6)),
                ("kv_einsum", "BSD,2KDH->2BSKH", (2, 1, 6, 5), (2, 3, 6)),
                ("attn_vec_einsum", "BTNH,NHD->BTD", (4, 5, 6), (2, 3, 4, 5))):
            layer = lora.Einsum(shape, init_fn=jax.nn.initializers.normal(1.), lora_config=config)
            x = jnp.asarray(rng.normal(size=inputs), jnp.float32)
            weights = layer.init(jax.random.key(0), equation, x)
            w, a, b = (np.asarray(weights["params"][key]) for key in ("w", "lora_a", "lora_b"))
            folded = w + lora_change(f"PaliGemma/llm/layers/attn/{name}/w", a, b)
            with jax.default_matmul_precision("highest"):  # A GPU rounds products to about 1e-3 by default.
                np.testing.assert_allclose(jnp.einsum(equation, x, folded), layer.apply(weights, equation, x),
                                           rtol=1e-3, atol=1e-4, err_msg=name)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(models, "MODELS", self.root))

    def save(self, path, **info):
        (self.root / path / "params").mkdir(parents=True)
        (self.root / path / "assets").mkdir()
        (self.root / path / models.INFO_FILE).write_text(json.dumps(info))

    def test_lookup_separates_trainings_from_complete_models(self):
        for step in (500, 1500, 1000):
            self.save(f"run/{step}", name="run", kind="finetuned", step=step)
        self.save("merged", name="merged", kind="merged")
        (self.root / "empty").mkdir()
        self.assertEqual(models.find_training("run").info["step"], 1500)
        self.assertEqual(models.find_training("run/500").info["step"], 500)
        self.assertEqual(models.find_model(self.root / "merged").name, "merged")
        self.assertEqual(models.find_model("pi05_droid").path, models.CHECKPOINT)
        # A training of all weights is complete as it is.
        self.save("whole", name="whole", kind="finetuned", trains="all", step=1000)
        self.assertEqual((models.find_model("whole").name, models.find_training("whole").name), ("whole", "whole"))
        for find, name in ((models.find_model, "run"), (models.find_training, "merged"),
                           (models.find_model, "nothing"), (models.find_training, "empty")):
            with self.assertRaises(ValueError):
                find(name)

    def test_model_is_refused_on_another_robot_setup(self):
        model = models.Model(self.root, {"name": "m", "robot": {"yaw_deg": 180., "fingertip_offset_mm": 80}})
        model.check_robot(yaw_deg=180., fingertip_offset_mm=80.)
        with self.assertRaisesRegex(ValueError, "another setup"):
            model.check_robot(yaw_deg=180., fingertip_offset_mm=60.)
        models.find_model("pi05_droid").check_robot(yaw_deg=0.)

    def test_command_line(self):
        args = parse_args(["merge", "run", "--alpha", ".25", ".5", "--only-language"])
        self.assertEqual((args.alpha, args.only_language), ([.25, .5], True))
        for bad in (["merge", "run", "--alpha", "2"], ["train", "123", "--setup", "lora", "--data", "x"],
                    ["train", "a", "--setup", "lora", "--data", "x", "--keep-every", "700"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                parse_args(bad)


@unittest.skipUnless(find_spec("openpi"), "needs the local group")
class ResumeTest(unittest.TestCase):
    def test_resuming_continues_with_the_next_frames(self):
        from vai_robotics.pi05_droid.finetune.train import ResumableSampler

        weights = np.arange(1., 11.)
        whole = ResumableSampler(weights, 4, seed=3)
        frames = list(whole) + list(whole) + list(whole)  # The loader starts it again after each 100 batches.
        for first in (0, 60, 100, 230):
            resumed = ResumableSampler(weights, 4, seed=3, first=first)
            rest = [i for _ in range(3) for i in resumed][:len(frames) - 4 * first]
            self.assertEqual(rest, frames[4 * first:])

    def test_restored_state_equals_the_saved_one(self):
        from flax import nnx
        import jax
        import jax.numpy as jnp
        import optax
        from openpi.training import utils
        from vai_robotics.pi05_droid.finetune import train

        class Tiny(nnx.Module):
            def __init__(self, seed):
                rngs = nnx.Rngs(seed)
                self.frozen, self.learned = nnx.Linear(3, 4, rngs=rngs), nnx.Linear(4, 2, rngs=rngs)

        learned = nnx.All(nnx.Param, nnx.PathContains("learned"))
        config = SimpleNamespace(trainable_filter=learned)

        def state_of(seed, ema):
            graph, params = nnx.split(Tiny(seed))
            tx, trained = optax.adamw(1e-3), params.filter(learned)
            opt_state = jax.tree.map(lambda x: x + seed, tx.init(trained))
            average = jax.tree.map(lambda x: x + .5, trained) if ema else None
            return utils.TrainState(step=seed, params=params, model_def=graph, tx=tx, opt_state=opt_state,
                                    ema_decay=.9 if ema else None, ema_params=average)

        stats = SimpleNamespace(asset_id="droid", norm_stats={})
        for ema in (False, True):
            # Tiny groups, so that the state is split into several.
            with self.subTest(ema=ema), patch.object(train, "_GROUP_BYTES", 40), TemporaryDirectory() as folder:
                saved, other = state_of(7, ema), state_of(1, ema)
                other = dataclasses.replace(other, params=nnx.State.merge(
                    other.params, saved.params.filter(nnx.Not(learned))))  # comes from the base model
                train._save(Path(folder), saved, config, stats, {}, keep=None)
                restored = train._restore(Path(folder) / "7", other, config)
                self.assertEqual(restored.step, 7)
                for part in ("params", "opt_state", "ema_params"):
                    want, got = getattr(saved, part), getattr(restored, part)
                    self.assertEqual(jax.tree.structure(want), jax.tree.structure(got))
                    for a, b in zip(jax.tree.leaves(want), jax.tree.leaves(got), strict=True):
                        np.testing.assert_array_equal(jnp.asarray(a), jnp.asarray(b))


if __name__ == "__main__":
    unittest.main()
