from functools import partial
from typing import FrozenSet, Iterable, Optional, Tuple

import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from serl_launcher.common import distributions as distrax
from serl_launcher.common.common import JaxRLTrainState
from serl_launcher.common.common import ModuleDict
from serl_launcher.common.common import nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.optimizers import make_optimizer
from serl_launcher.common.typing import Batch
from serl_launcher.common.typing import Data
from serl_launcher.common.typing import Params
from serl_launcher.common.typing import PRNGKey
from serl_launcher.networks.actor_critic_nets import Confidence
from serl_launcher.networks.actor_critic_nets import Critic
from serl_launcher.networks.actor_critic_nets import GraspCritic
from serl_launcher.networks.actor_critic_nets import Policy
from serl_launcher.networks.actor_critic_nets import ensemblize
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.networks.lagrange import LeqLagrangeMultiplier
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack


class SACAgentHybridSingleArm(flax.struct.PyTreeNode):
    """
    Online actor-critic supporting several different algorithms depending on configuration:
     - SAC (default)
     - TD3 (policy_kwargs={"std_parameterization": "fixed", "fixed_std": 0.1})
     - REDQ (critic_ensemble_size=10, critic_subsample_size=2)
     - SAC-ensemble (critic_ensemble_size>>1)
    
    Compared to SACAgent (in sac.py), this agent has a hybrid policy, with the gripper actions
    learned using DQN. Use this agent for single arm setups.
    """

    state: JaxRLTrainState
    config: dict = nonpytree_field()

    def forward_critic(
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> jax.Array:
        """
        Forward pass for critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            observations,
            actions,
            name="critic",
            rngs={"dropout": rng} if train else {},
            train=train,
        )

    def forward_target_critic(
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
    ) -> jax.Array:
        """
        Forward pass for target critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.forward_critic(
            observations, actions, rng=rng, grad_params=self.state.target_params
        )
    
    def forward_grasp_critic(
        self,
        observations: Data,
        rng: PRNGKey,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> jax.Array:
        """
        Forward pass for critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            observations,
            name="grasp_critic",
            rngs={"dropout": rng} if train else {},
            train=train,
        )

    def forward_target_grasp_critic(
        self,
        observations: Data, 
        rng: PRNGKey,
    ) -> jax.Array:
        """
        Forward pass for target critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.forward_grasp_critic(
            observations, rng=rng, grad_params=self.state.target_params
        )

    def forward_cost_critic(
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> jax.Array:
        """Forward pass for the intervention-cost critic."""
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            observations,
            actions,
            name="cost_critic",
            rngs={"dropout": rng} if train else {},
            train=train,
        )

    def forward_target_cost_critic(
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
    ) -> jax.Array:
        return self.forward_cost_critic(
            observations, actions, rng=rng, grad_params=self.state.target_params
        )

    def forward_intervention(
        self, *, grad_params: Optional[Params] = None
    ) -> jnp.ndarray:
        """Return the current intervention-rate Lagrange multiplier."""
        return self.state.apply_fn(
            {"params": grad_params or self.state.params}, name="intervention"
        )

    def intervention_lagrange_penalty(
        self, rate: jnp.ndarray, *, grad_params: Optional[Params] = None
    ) -> jnp.ndarray:
        """Lagrange penalty for the intervention-rate constraint."""
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            lhs=rate,
            rhs=self.config["target_intervention_rate"],
            name="intervention",
        )

    def forward_policy( # type: ignore              
        self,
        observations: Data,
        rng: Optional[PRNGKey] = None,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> distrax.Distribution:
        """
        Forward pass for policy network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            observations,
            name="actor",
            rngs={"dropout": rng} if train else {},
            train=train,
        )

    def forward_temperature(
        self, *, grad_params: Optional[Params] = None
    ) -> distrax.Distribution:
        """
        Forward pass for temperature Lagrange multiplier.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.state.apply_fn(
            {"params": grad_params or self.state.params}, name="temperature"
        )

    def temperature_lagrange_penalty(
        self, entropy: jnp.ndarray, *, grad_params: Optional[Params] = None
    ) -> distrax.Distribution:
        """
        Forward pass for Lagrange penalty for temperature.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            lhs=entropy,
            rhs=self.config["target_entropy"],
            name="temperature",
        )

    def forward_confidence(
        self,
        observations: Data,
        rng: Optional[PRNGKey] = None,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> jnp.ndarray:
        """Forward pass for the intervention-confidence logit."""
        if train:
            assert rng is not None, "Must specify rng when training"

        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            observations,
            name="confidence",
            rngs={"dropout": rng} if train else {},
            train=train,
        )

    @jax.jit
    def predict_res_confidence(self, observations: Data) -> jnp.ndarray:
        """Probability in [0, 1] that a human would intervene at this state."""
        logits = self.forward_confidence(observations, train=False)
        return jax.nn.sigmoid(logits)

    @jax.jit
    def predict_policy_entropy(
        self, observations: Data, seed: PRNGKey
    ) -> jnp.ndarray:
        """Single-sample policy entropy, matching the training log (-log_prob)."""
        dist = self.forward_policy(observations, rng=seed, train=False)
        _, log_probs = dist.sample_and_log_prob(seed=seed)
        return -log_probs

    def confidence_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """Binary cross-entropy against the recorded intervention label."""
        labels = batch["intervened"].astype(jnp.float32)
        logits = self.forward_confidence(
            batch["observations"], rng=rng, grad_params=params
        )
        confidence_loss = jnp.mean(
            optax.sigmoid_binary_cross_entropy(logits, labels)
        )
        info = {
            "confidence_loss": confidence_loss,
            "confidence": jax.nn.sigmoid(logits).mean(),
        }
        return confidence_loss, info

    def _compute_next_actions(self, batch, rng):
        """shared computation between loss functions"""
        batch_size = batch["rewards"].shape[0]

        next_action_distributions = self.forward_policy(
            batch["next_observations"], rng=rng
        )
        
        next_actions, next_actions_log_probs = next_action_distributions.sample_and_log_prob(seed=rng)
        chex.assert_shape(next_actions_log_probs, (batch_size,))

        return next_actions, next_actions_log_probs

    def _greedy_grasp_actions(self, observations, rng):
        """Gripper actions for the cost critic, in the env's {-1, 0, 1} space."""
        grasp_qs = self.forward_grasp_critic(observations, rng=rng)
        return (grasp_qs.argmax(axis=-1) - 1).astype(jnp.float32)[..., None]

    def critic_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """classes that inherit this class can change this function"""
        batch_size = batch["rewards"].shape[0]
        # Extract continuous actions for critic
        actions = batch["actions"][..., :-1]

        rng, next_action_sample_key = jax.random.split(rng)
        next_actions, next_actions_log_probs = self._compute_next_actions(
            batch, next_action_sample_key
        )

        # Evaluate next Qs for all ensemble members (cheap because we're only doing the forward pass)
        target_next_qs = self.forward_target_critic(
            batch["next_observations"],
            next_actions,
            rng=rng,
        )  # (critic_ensemble_size, batch_size)

        # Subsample if requested
        if self.config["critic_subsample_size"] is not None:
            rng, subsample_key = jax.random.split(rng)
            subsample_idcs = jax.random.randint(
                subsample_key,
                (self.config["critic_subsample_size"],),
                0,
                self.config["critic_ensemble_size"],
            )
            target_next_qs = target_next_qs[subsample_idcs]

        # Minimum Q across (subsampled) ensemble members
        target_next_min_q = target_next_qs.min(axis=0)
        chex.assert_shape(target_next_min_q, (batch_size,))

        target_q = (
            batch["rewards"]
            + self.config["discount"] * batch["masks"] * target_next_min_q
        )
        chex.assert_shape(target_q, (batch_size,))

        if self.config["backup_entropy"]:
            temperature = self.forward_temperature()
            target_q = target_q - temperature * next_actions_log_probs

        predicted_qs = self.forward_critic(
            batch["observations"], actions, rng=rng, grad_params=params
        )

        chex.assert_shape(
            predicted_qs, (self.config["critic_ensemble_size"], batch_size)
        )
        target_qs = target_q[None].repeat(self.config["critic_ensemble_size"], axis=0)
        chex.assert_equal_shape([predicted_qs, target_qs])
        critic_loss = jnp.mean((predicted_qs - target_qs) ** 2)

        info = {
            "critic_loss": critic_loss,
            "predicted_qs": jnp.mean(predicted_qs),
            "target_qs": jnp.mean(target_qs),
            "rewards": batch["rewards"].mean(),
        }

        return critic_loss, info
    

    def grasp_critic_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """classes that inherit this class can change this function"""

        batch_size = batch["rewards"].shape[0]
        grasp_action = jnp.round(batch["actions"][..., -1]).astype(jnp.int16) + 1 # Cast env action from [-1, 1] to {0, 1, 2}

         # Evaluate next grasp Qs for all ensemble members (cheap because we're only doing the forward pass)
        target_next_grasp_qs = self.forward_target_grasp_critic(
            batch["next_observations"],
            rng=rng,
        )
        chex.assert_shape(target_next_grasp_qs, (batch_size, 3))

        # Select target next grasp Q based on the gripper action that maximizes the current grasp Q
        next_grasp_qs = self.forward_grasp_critic(
            batch["next_observations"],
            rng=rng,
        )
        # For DQN, select actions using online network, evaluate with target network
        best_next_grasp_action = next_grasp_qs.argmax(axis=-1) 
        chex.assert_shape(best_next_grasp_action, (batch_size,))
        
        target_next_grasp_q = target_next_grasp_qs[jnp.arange(batch_size), best_next_grasp_action]
        chex.assert_shape(target_next_grasp_q, (batch_size,))

        # Compute target Q-values. Subtract the intervention cost so the
        # gripper Q values prefer actions that avoid human takeovers. Demo
        # rows are human corrections, not policy behavior, so mask the cost.
        grasp_rewards = batch["rewards"] + batch["grasp_penalty"]
        target_grasp_q = grasp_rewards + self.config["discount"] * batch["masks"] * target_next_grasp_q
        info = {
            "grasp_critic_loss": None,
            "predicted_grasp_qs": None,
            "target_grasp_qs": None,
            "grasp_rewards": grasp_rewards.mean(),
        }
        if self.config["use_intervention_cost"]:
            online_mask = batch.get(
                "online_mask", jnp.ones((batch_size,), dtype=jnp.float32)
            )
            mask_sum = jnp.maximum(online_mask.sum(), 1.0)
            intervention_multiplier = self.forward_intervention()
            cost_qs = self.forward_cost_critic(
                batch["observations"],
                batch["actions"],
                rng=rng,
            )
            cost_q = jnp.maximum(cost_qs.max(axis=0), 0.0)
            # Match the actor's rate penalty: (1 - discount) * cost-to-go.
            cost_rate = (1.0 - self.config["discount"]) * cost_q
            target_grasp_q = target_grasp_q - intervention_multiplier * online_mask * cost_rate
            info["intervention_cost_q"] = jnp.sum(online_mask * cost_q) / mask_sum
        chex.assert_shape(target_grasp_q, (batch_size,))

        # Forward pass through the online grasp critic to get predicted Q-values
        predicted_grasp_qs = self.forward_grasp_critic(
            batch["observations"], 
            rng=rng, 
            grad_params=params
        )
        chex.assert_shape(predicted_grasp_qs, (batch_size, 3))
        
        # Select the predicted Q-values for the taken grasp actions in the batch
        predicted_grasp_q = predicted_grasp_qs[jnp.arange(batch_size), grasp_action]
        chex.assert_shape(predicted_grasp_q, (batch_size,))
        
        # Compute MSE loss between predicted and target Q-values
        chex.assert_equal_shape([predicted_grasp_q, target_grasp_q])
        grasp_critic_loss = jnp.mean((predicted_grasp_q - target_grasp_q) ** 2)

        info.update(
            {
                "grasp_critic_loss": grasp_critic_loss,
                "predicted_grasp_qs": jnp.mean(predicted_grasp_q),
                "target_grasp_qs": jnp.mean(target_grasp_q),
            }
        )

        return grasp_critic_loss, info

    def cost_critic_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """Bellman regression for the intervention-cost critic.

        The per-step cost is the ``intervened`` takeover label. The loss is
        masked to online transitions because the demo buffer contains only
        human corrections and would bias the cost estimate upward.
        """
        batch_size = batch["rewards"].shape[0]
        actions = batch["actions"]
        online_mask = batch.get(
            "online_mask", jnp.ones((batch_size,), dtype=jnp.float32)
        )

        rng, next_action_sample_key, grasp_rng = jax.random.split(rng, 3)
        next_actions, _ = self._compute_next_actions(batch, next_action_sample_key)
        next_actions = jnp.concatenate(
            [next_actions, self._greedy_grasp_actions(batch["next_observations"], grasp_rng)],
            axis=-1,
        )

        target_next_cost_qs = self.forward_target_cost_critic(
            batch["next_observations"], next_actions, rng=rng
        )

        if self.config["critic_subsample_size"] is not None:
            rng, subsample_key = jax.random.split(rng)
            subsample_idcs = jax.random.randint(
                subsample_key,
                (self.config["critic_subsample_size"],),
                0,
                self.config["critic_ensemble_size"],
            )
            target_next_cost_qs = target_next_cost_qs[subsample_idcs]

        # Conservative cost-to-go; costs are non-negative.
        target_next_cost_q = jnp.maximum(target_next_cost_qs.max(axis=0), 0.0)
        cost = batch["intervened"].astype(jnp.float32)
        target_cost_q = (
            cost + self.config["discount"] * batch["masks"] * target_next_cost_q
        )
        chex.assert_shape(target_cost_q, (batch_size,))

        predicted_cost_qs = self.forward_cost_critic(
            batch["observations"], actions, rng=rng, grad_params=params
        )
        chex.assert_shape(
            predicted_cost_qs, (self.config["critic_ensemble_size"], batch_size)
        )
        target_cost_qs = target_cost_q[None].repeat(
            self.config["critic_ensemble_size"], axis=0
        )
        chex.assert_equal_shape([predicted_cost_qs, target_cost_qs])

        mask_sum = jnp.maximum(online_mask.sum(), 1.0)
        cost_critic_loss = jnp.sum(
            online_mask * jnp.mean((predicted_cost_qs - target_cost_qs) ** 2, axis=0)
        ) / mask_sum

        info = {
            "cost_critic_loss": cost_critic_loss,
            "predicted_cost_qs": jnp.sum(
                online_mask * predicted_cost_qs.mean(axis=0)
            )
            / mask_sum,
            "target_cost_qs": jnp.sum(online_mask * target_cost_q) / mask_sum,
            "cost_labels": jnp.sum(online_mask * cost) / mask_sum,
        }

        return cost_critic_loss, info

    def policy_loss_fn(self, batch, params: Params, rng: PRNGKey):
        batch_size = batch["rewards"].shape[0]
        temperature = self.forward_temperature()

        rng, policy_rng, sample_rng, critic_rng = jax.random.split(rng, 4)
        action_distributions = self.forward_policy(
            batch["observations"], rng=policy_rng, grad_params=params
        )
        actions, log_probs = action_distributions.sample_and_log_prob(seed=sample_rng)

        predicted_qs = self.forward_critic(
            batch["observations"],
            actions,
            rng=critic_rng,
        )
        predicted_q = predicted_qs.mean(axis=0)
        chex.assert_shape(predicted_q, (batch_size,))
        chex.assert_shape(log_probs, (batch_size,))

        actor_objective = predicted_q - temperature * log_probs
        actor_loss = -jnp.mean(actor_objective)
        info = {
            "actor_loss": actor_loss,
            "temperature": temperature,
            "entropy": -log_probs.mean(),
        }

        if self.config["use_intervention_cost"]:
            rng, cost_rng, grasp_rng = jax.random.split(rng, 3)
            intervention_multiplier = self.forward_intervention()
            cost_actions = jnp.concatenate(
                [actions, self._greedy_grasp_actions(batch["observations"], grasp_rng)],
                axis=-1,
            )
            predicted_cost_qs = self.forward_cost_critic(
                batch["observations"], cost_actions, rng=cost_rng
            )
            predicted_cost_q = jnp.maximum(predicted_cost_qs.max(axis=0), 0.0)
            chex.assert_shape(predicted_cost_q, (batch_size,))

            # Mask the cost term to online rows: demo transitions are human
            # corrections, not policy behavior, and would bias the cost estimate.
            online_mask = batch.get(
                "online_mask", jnp.ones((batch_size,), dtype=jnp.float32)
            )
            mask_sum = jnp.maximum(online_mask.sum(), 1.0)
            # (1 - discount) turns the discounted cost-to-go into a rate estimate.
            cost_rate = (1.0 - self.config["discount"]) * predicted_cost_q
            cost_rate = jnp.sum(online_mask * cost_rate) / mask_sum

            actor_loss = actor_loss + intervention_multiplier * cost_rate
            info.update(
                {
                    "actor_loss": actor_loss,
                    "predicted_cost_q": jnp.sum(online_mask * predicted_cost_q) / mask_sum,
                    "cost_rate": cost_rate,
                    "intervention_multiplier": intervention_multiplier,
                }
            )

        return actor_loss, info

    def temperature_loss_fn(self, batch, params: Params, rng: PRNGKey):
        rng, next_action_sample_key = jax.random.split(rng)
        next_actions, next_actions_log_probs = self._compute_next_actions(
            batch, next_action_sample_key
        )

        entropy = -next_actions_log_probs.mean()
        temperature_loss = self.temperature_lagrange_penalty(
            entropy,
            grad_params=params,
        )
        return temperature_loss, {"temperature_loss": temperature_loss}
    
    def intervention_loss_fn(self, rate, params: Params, rng: PRNGKey):
        """Dual ascent on the measured intervention rate."""
        rate = jnp.asarray(rate)
        intervention_loss = self.intervention_lagrange_penalty(
            rate,
            grad_params=params,
        )
        multiplier = self.forward_intervention()
        return intervention_loss, {
            "intervention_loss": intervention_loss,
            "intervention_rate": rate,
            "intervention_multiplier": multiplier,
        }

    def loss_fns(self, batch, intervention_rate=None):
        if intervention_rate is None:
            intervention_rate = self.config["target_intervention_rate"]
        loss_fns = {
            "critic": partial(self.critic_loss_fn, batch),
            "grasp_critic": partial(self.grasp_critic_loss_fn, batch),
            "actor": partial(self.policy_loss_fn, batch),
            "temperature": partial(self.temperature_loss_fn, batch),
            "confidence": partial(self.confidence_loss_fn, batch),
        }
        if self.config["use_intervention_cost"]:
            loss_fns["cost_critic"] = partial(self.cost_critic_loss_fn, batch)
            loss_fns["intervention"] = partial(
                self.intervention_loss_fn, intervention_rate
            )
        return loss_fns

    @partial(jax.jit, static_argnames=("pmap_axis", "networks_to_update"))
    def update(
        self,
        batch: Batch,
        *,
        pmap_axis: Optional[str] = None,
        networks_to_update: Optional[FrozenSet[str]] = None,
        **kwargs
    ) -> Tuple["SACAgentHybridSingleArm", dict]:
        """
        Take one gradient step on all (or a subset) of the networks in the agent.

        Parameters:
            batch: Batch of data to use for the update. Should have keys:
                "observations", "actions", "next_observations", "rewards", "masks".
            pmap_axis: Axis to use for pmap (if None, no pmap is used).
            networks_to_update: Names of networks to update (default: all networks).
                For example, in high-UTD settings it's common to update the critic
                many times and only update the actor (and other networks) once.
            intervention_rate: Optional measured intervention rate for the
                Lagrange dual update; defaults to the configured target.
        Returns:
            Tuple of (new agent, info dict).
        """
        batch_size = batch["rewards"].shape[0]
        chex.assert_tree_shape_prefix(batch, (batch_size,))
        # Upstream hardcodes 7 here; any action_dim works (continuous dims + 1 discrete gripper),
        # e.g. 4 for xyz + gripper.
        chex.assert_shape(batch["actions"], (batch_size, None))

        if self.config["image_keys"][0] not in batch["next_observations"]:
            batch = _unpack(batch)
        rng, aug_rng = jax.random.split(self.state.rng)
        if "augmentation_function" in self.config.keys() and self.config["augmentation_function"] is not None:
            batch = self.config["augmentation_function"](batch, aug_rng)

        batch = batch.copy(
            add_or_replace={"rewards": batch["rewards"] + self.config["reward_bias"]}
        )

        # Compute gradients and update params
        loss_fns = self.loss_fns(batch, **kwargs)
        if networks_to_update is None:
            networks_to_update = frozenset(loss_fns.keys())

        # Only compute gradients for specified steps
        assert networks_to_update.issubset(
            loss_fns.keys()
        ), f"Invalid gradient steps: {networks_to_update}"
        for key in loss_fns.keys() - networks_to_update:
            loss_fns[key] = lambda params, rng: (0.0, {})

        new_state, info = self.state.apply_loss_fns(
            loss_fns, pmap_axis=pmap_axis, has_aux=True
        )

        # Update target network (if requested)
        if "critic" in networks_to_update:
            new_state = new_state.target_update(self.config["soft_target_update_rate"])

        # Update RNG
        new_state = new_state.replace(rng=rng)

        # Log learning rates
        for name, opt_state in new_state.opt_states.items():
            if (
                hasattr(opt_state, "hyperparams")
                and "learning_rate" in opt_state.hyperparams.keys()
            ):
                info[f"{name}_lr"] = opt_state.hyperparams["learning_rate"]

        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("argmax"))
    def sample_actions(
        self,
        observations: Data,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = False,
        **kwargs,
    ) -> jnp.ndarray:
        """
        Sample actions from the policy network, **using an external RNG** (or approximating the argmax by the mode).
        The internal RNG will not be updated.
        """

        dist = self.forward_policy(observations, rng=seed, train=False)
        if argmax:
            ee_actions = dist.mode()
        else:
            ee_actions = dist.sample(seed=seed)
        
        seed, grasp_key = jax.random.split(seed, 2)
        grasp_q_values = self.forward_grasp_critic(observations, rng=grasp_key, train=False)
        
        # Select grasp actions based on the grasp Q-values
        grasp_action = grasp_q_values.argmax(axis=-1)
        grasp_action = grasp_action - 1 # Mapping back to {-1, 0, 1}

        return jnp.concatenate([ee_actions, grasp_action[..., None]], axis=-1)

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: Data,
        actions: jnp.ndarray,
        # Models
        actor_def: nn.Module,
        critic_def: nn.Module,
        grasp_critic_def: nn.Module,
        cost_critic_def: nn.Module,
        temperature_def: nn.Module,
        intervention_def: nn.Module,
        confidence_def: nn.Module,
        # Optimizer
        actor_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        critic_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        grasp_critic_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        cost_critic_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        temperature_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        intervention_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        confidence_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        # Algorithm config
        discount: float = 0.95,
        soft_target_update_rate: float = 0.005,
        target_entropy: Optional[float] = None,
        target_intervention_rate: float = 0.05,
        entropy_per_dim: bool = False,
        backup_entropy: bool = False,
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        image_keys: Iterable[str] = None,
        augmentation_function: Optional[callable] = None,
        reward_bias: float = 0.0,
        use_intervention_cost: bool = True,
        **kwargs,
    ):
        if use_intervention_cost:
            networks = {
                "actor": actor_def,
                "critic": critic_def,
                "grasp_critic": grasp_critic_def,
                "cost_critic": cost_critic_def,
                "temperature": temperature_def,
                "intervention": intervention_def,
                "confidence": confidence_def,
            }
            txs = {
                "actor": make_optimizer(**actor_optimizer_kwargs),
                "critic": make_optimizer(**critic_optimizer_kwargs),
                "grasp_critic": make_optimizer(**grasp_critic_optimizer_kwargs),
                "cost_critic": make_optimizer(**cost_critic_optimizer_kwargs),
                "temperature": make_optimizer(**temperature_optimizer_kwargs),
                "intervention": make_optimizer(**intervention_optimizer_kwargs),
                "confidence": make_optimizer(**confidence_optimizer_kwargs),
            }
        else:
            networks = {
                "actor": actor_def,
                "critic": critic_def,
                "grasp_critic": grasp_critic_def,
                "temperature": temperature_def,
                "confidence": confidence_def,
            }
            txs = {
                "actor": make_optimizer(**actor_optimizer_kwargs),
                "critic": make_optimizer(**critic_optimizer_kwargs),
                "grasp_critic": make_optimizer(**grasp_critic_optimizer_kwargs),
                "temperature": make_optimizer(**temperature_optimizer_kwargs),
                "confidence": make_optimizer(**confidence_optimizer_kwargs),
            }

        model_def = ModuleDict(networks)

        rng, init_rng = jax.random.split(rng)

        init_kwargs = {
            "actor": [observations],
            "critic": [observations, actions[..., :-1]],
            "grasp_critic": [observations],
            "temperature": [],
            "confidence": [observations],
        }
        if use_intervention_cost:
            init_kwargs["cost_critic"] = [observations, actions]
            init_kwargs["intervention"] = []
        params = model_def.init(init_rng, **init_kwargs)["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=txs,
            target_params=params,
            rng=create_rng,
        )

        # Config
        assert not entropy_per_dim, "Not implemented"
        if target_entropy is None:
            target_entropy = -actions.shape[-1] / 2

        return cls(
            state=state,
            config=dict(
                critic_ensemble_size=critic_ensemble_size,
                critic_subsample_size=critic_subsample_size,
                discount=discount,
                soft_target_update_rate=soft_target_update_rate,
                target_entropy=target_entropy,
                target_intervention_rate=target_intervention_rate,
                backup_entropy=backup_entropy,
                image_keys=image_keys,
                reward_bias=reward_bias,
                augmentation_function=augmentation_function,
                use_intervention_cost=use_intervention_cost,
                **kwargs,
            ),
        )

    @classmethod
    def create_pixels(
        cls,
        rng: PRNGKey,
        observations: Data,
        actions: jnp.ndarray,
        # Model architecture
        encoder_type: str = "resnet-pretrained",
        use_proprio: bool = False,
        critic_network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        cost_critic_network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        grasp_critic_network_kwargs: dict = {
            "hidden_dims": [128, 128],
        },
        policy_network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        confidence_network_kwargs: Optional[dict] = None,
        policy_kwargs: dict = {
            "tanh_squash_distribution": True,
            "std_parameterization": "uniform",
        },
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        temperature_init: float = 1.0,
        intervention_init: float = 1.0,
        target_intervention_rate: float = 0.05,
        use_intervention_cost: bool = True,
        image_keys: Iterable[str] = ("image",),
        augmentation_function: Optional[callable] = None,
        # Optional pre-built encoder (frozen RL-token / timm features); skips the image
        # encoders below. Same convention as ``SACAgent.create_pixels`` in sac.py.
        encoder_def: Optional[nn.Module] = None,
        enable_stacking: bool = True,
        **kwargs,
    ):
        """
        Create a new pixel-based agent, with no encoders.
        """

        policy_network_kwargs["activate_final"] = True
        critic_network_kwargs["activate_final"] = True
        if use_intervention_cost:
            cost_critic_network_kwargs["activate_final"] = True

        if encoder_def is None:
            if encoder_type == "resnet":
                from serl_launcher.vision.resnet_v1 import resnetv1_configs

                encoders = {
                    image_key: resnetv1_configs["resnetv1-10"](
                        pooling_method="spatial_learned_embeddings",
                        num_spatial_blocks=8,
                        bottleneck_dim=256,
                        name=f"encoder_{image_key}",
                    )
                    for image_key in image_keys
                }
            elif encoder_type == "resnet-pretrained":
                from serl_launcher.vision.resnet_v1 import PreTrainedResNetEncoder
                from serl_launcher.vision.resnet_v1 import resnetv1_configs

                pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
                    pre_pooling=True,
                    name="pretrained_encoder",
                )
                encoders = {
                    image_key: PreTrainedResNetEncoder(
                        pooling_method="spatial_learned_embeddings",
                        num_spatial_blocks=8,
                        bottleneck_dim=256,
                        pretrained_encoder=pretrained_encoder,
                        name=f"encoder_{image_key}",
                    )
                    for image_key in image_keys
                }
            else:
                raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

            encoder_def = EncodingWrapper(
                encoder=encoders,
                use_proprio=use_proprio,
                enable_stacking=enable_stacking,
                image_keys=image_keys,
            )

        encoders = {
            "critic": encoder_def,
            "actor": encoder_def,
            "grasp_critic": encoder_def,
        }

        # Define networks
        critic_backbone = partial(MLP, **critic_network_kwargs)
        critic_backbone = ensemblize(critic_backbone, critic_ensemble_size)(
            name="critic_ensemble"
        )
        critic_def = partial(
            Critic, encoder=encoders["critic"], network=critic_backbone
        )(name="critic")

        if use_intervention_cost:
            encoders["cost_critic"] = encoder_def
            cost_critic_backbone = partial(MLP, **cost_critic_network_kwargs)
            cost_critic_backbone = ensemblize(cost_critic_backbone, critic_ensemble_size)(
                name="cost_critic_ensemble"
            )
            cost_critic_def = partial(
                Critic, encoder=encoders["cost_critic"], network=cost_critic_backbone
            )(name="cost_critic")
        else:
            cost_critic_def = None

        grasp_critic_backbone = MLP(**grasp_critic_network_kwargs)
        grasp_critic_def = partial(
            GraspCritic, encoder=encoders["grasp_critic"], network=grasp_critic_backbone
        )(name="grasp_critic")
        
        policy_def = Policy(
            encoder=encoders["actor"],
            network=MLP(**policy_network_kwargs),
            action_dim=actions.shape[-1]-1,
            **policy_kwargs,
            name="actor",
        )

        # Share the actor's encoder and default to the same MLP layout so the
        # confidence head sees the exact observation encoding used for actions.
        if confidence_network_kwargs is None:
            confidence_network_kwargs = dict(policy_network_kwargs)
        confidence_def = Confidence(
            encoder=encoders["actor"],
            network=MLP(**confidence_network_kwargs),
            name="confidence",
        )

        temperature_def = GeqLagrangeMultiplier(
            init_value=temperature_init,
            constraint_shape=(),
            constraint_type="geq",
            name="temperature",
        )

        if use_intervention_cost:
            intervention_def = LeqLagrangeMultiplier(
                init_value=intervention_init,
                constraint_shape=(),
                name="intervention",
            )
        else:
            intervention_def = None

        agent = cls.create(
            rng,
            observations,
            actions,
            actor_def=policy_def,
            critic_def=critic_def,
            grasp_critic_def=grasp_critic_def,
            cost_critic_def=cost_critic_def,
            temperature_def=temperature_def,
            intervention_def=intervention_def,
            confidence_def=confidence_def,
            target_intervention_rate=target_intervention_rate,
            use_intervention_cost=use_intervention_cost,
            critic_ensemble_size=critic_ensemble_size,
            critic_subsample_size=critic_subsample_size,
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            **kwargs,
        )

        if "pretrained" in encoder_type:  # load pretrained weights for ResNet-10
            from serl_launcher.utils.train_utils import load_resnet10_params
            agent = load_resnet10_params(agent, image_keys)

        return agent
