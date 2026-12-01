"""PPO extension for the PIE estimator objectives."""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from .symmetry import MIRROR_MEMORY, mirror_joint, mirror_observations


class PIEPPO(PPO):

  def __init__(
    self,
    *args,
    auxiliary_loss_coef: float = 1.0,
    velocity_loss_coef: float = 1.0,
    foot_clearance_loss_coef: float = 1.0,
    height_reconstruction_loss_coef: float = 1.0,
    successor_loss_coef: float = 1.0,
    kl_loss_coef: float = 4.0,
    successor_target_group: str = "successor_target",
    mirror_loss_coef: float = 0.0,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.auxiliary_loss_coef = auxiliary_loss_coef
    self.auxiliary_coefficients = {
      "velocity": velocity_loss_coef,
      "foot_clearance": foot_clearance_loss_coef,
      "height_reconstruction": height_reconstruction_loss_coef,
      "successor": successor_loss_coef,
      "kl": kl_loss_coef,
    }
    self.successor_target_group = successor_target_group
    self.mirror_loss_coef = mirror_loss_coef
    # GRU state of the mirrored rollout, advanced alongside the real one.
    self.mirror_memory: torch.Tensor | None = None
    if mirror_loss_coef > 0:
      steps, envs = self.storage.observations.batch_size
      width = self.actor.memory_num_layers * self.actor.memory_hidden_dim
      self.storage.observations.set(
        MIRROR_MEMORY, torch.zeros(steps, envs, width, device=self.device)
      )

  def _advance_mirror_memory(self, obs: TensorDict) -> torch.Tensor:
    """Step the GRU on the mirrored observation; return the state it started from."""
    actor = self.actor
    memory = self.mirror_memory
    if memory is None:
      memory = torch.zeros(
        actor.memory_num_layers, obs.batch_size[0], actor.memory_hidden_dim,
        device=self.device,
      )
    real_memory = actor.memory_hidden
    actor.memory_hidden = memory
    try:
      actor(mirror_observations(obs))
      self.mirror_memory = actor.memory_hidden
    finally:
      actor.memory_hidden = real_memory
    return memory.transpose(0, 1).flatten(1)

  def _mirror_loss(self, batch: RolloutStorage.Batch) -> torch.Tensor:
    """Regress the action mean on mirrored states onto M(mu(s)).

    Must run after the real forward pass: its action mean is the detached
    target, so symmetry is learned without off-policy PPO ratios.
    """
    actor = self.actor
    target = mirror_joint(actor.output_mean.detach())
    memory = batch.observations[MIRROR_MEMORY][0].unflatten(
      -1, (actor.memory_num_layers, actor.memory_hidden_dim)
    ).transpose(0, 1).contiguous()
    mean = actor(mirror_observations(batch.observations), masks=batch.masks, hidden_state=memory)
    return (mean - target).square().mean()

  def act(self, obs):
    """Collect recurrent rollouts without retaining the rollout graph."""
    with torch.no_grad():
      self.transition.hidden_states = (
        self.actor.get_hidden_state(),
        self.critic.get_hidden_state(),
      )
      self.transition.actions = self.actor(obs, stochastic_output=True).detach()
      self.transition.values = self.critic(obs).detach()
      self.transition.actions_log_prob = self.actor.get_output_log_prob(
        self.transition.actions
      ).detach()
      self.transition.distribution_params = tuple(
        param.detach() for param in self.actor.output_distribution_params
      )
      mirror_memory = self._advance_mirror_memory(obs) if self.mirror_loss_coef > 0 else None
    # Replacing supervision fields must not mutate the environment's cache.
    self.transition.observations = obs.clone(recurse=False)
    if mirror_memory is not None:
      self.transition.observations[MIRROR_MEMORY] = mirror_memory
    return self.transition.actions

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    """Store the clean next proprioception as PIE's successor target."""
    if self.transition.observations is None:
      raise RuntimeError("PIEPPO.process_env_step() was called before act().")
    self.transition.observations[self.successor_target_group] = obs[
      self.successor_target_group
    ].clone()
    # mjlab returns post-reset observations for both falls and timeouts.
    # These are not successors of the terminal physical state.
    self.transition.observations["successor_valid"] = (~dones.bool()).float().unsqueeze(-1)
    super().process_env_step(obs, rewards, dones, extras)
    if self.mirror_memory is not None:
      self.mirror_memory[:, dones.bool()] = 0.0

  def update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_auxiliary = {name: 0.0 for name in self.auxiliary_coefficients}
    mean_extra_metrics: dict[str, float] = {}
    mean_rnd_loss = 0.0 if self.rnd else None
    mean_mirror_loss = 0.0

    if self.actor.is_recurrent or self.critic.is_recurrent:
      generator = self.storage.recurrent_mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    else:
      generator = self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )

    auxiliary_batch_size = self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
    for batch_index, batch in enumerate(generator):
      assert batch.observations is not None
      assert batch.actions is not None
      assert batch.advantages is not None
      assert batch.old_actions_log_prob is not None
      assert batch.old_distribution_params is not None
      assert batch.values is not None
      assert batch.returns is not None
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1.0e-8
          )

      _actions, auxiliary_losses = self.actor.forward_with_auxiliary(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
      )
      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[1],
      )
      distribution_params = tuple(
        param[:original_batch_size]
        for param in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )
          kl_mean = torch.mean(kl)
          if self.is_multi_gpu:
            torch.distributed.all_reduce(
              kl_mean, op=torch.distributed.ReduceOp.SUM
            )
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif 0.0 < kl_mean < self.desired_kl / 2.0:
              self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(
        actions_log_prob - torch.squeeze(batch.old_actions_log_prob)
      )
      surrogate = -torch.squeeze(batch.advantages) * ratio
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_loss = torch.max(
          (values - batch.returns).square(),
          (value_clipped - batch.returns).square(),
        ).mean()
      else:
        value_loss = (batch.returns - values).square().mean()

      weighted_auxiliary = sum(
        self.auxiliary_coefficients[name] * auxiliary_losses[name]
        for name in self.auxiliary_coefficients
      )
      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy.mean()
        + self.auxiliary_loss_coef * weighted_auxiliary
      )
      if self.mirror_loss_coef > 0:
        mirror_loss = self._mirror_loss(batch)
        loss = loss + self.mirror_loss_coef * mirror_loss
        mean_mirror_loss += mirror_loss.item()

      if self.rnd:
        with torch.no_grad():
          rnd_state = self.rnd.get_rnd_state(
            batch.observations[:original_batch_size]
          )
          rnd_state = self.rnd.state_normalizer(rnd_state)
        predicted_embedding = self.rnd.predictor(rnd_state)
        target_embedding = self.rnd.target(rnd_state).detach()
        rnd_loss = nn.functional.mse_loss(predicted_embedding, target_embedding)

      extra_loss, extra_metrics = self._compute_auxiliary_loss(auxiliary_batch_size, batch_index)
      loss = loss + extra_loss
      self.optimizer.zero_grad()
      loss.backward()
      if self.rnd:
        assert self.rnd_optimizer is not None
        self.rnd_optimizer.zero_grad()
        rnd_loss.backward()

      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      if self.rnd_optimizer:
        self.rnd_optimizer.step()
      self._after_auxiliary_update()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      for name, value in auxiliary_losses.items():
        mean_auxiliary[name] += value.item()
      if mean_rnd_loss is not None:
        mean_rnd_loss += rnd_loss.item()
      for key, value in extra_metrics.items():
        mean_extra_metrics[key] = mean_extra_metrics.get(key, 0.0) + value.detach().item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    mean_auxiliary = {
      name: value / num_updates for name, value in mean_auxiliary.items()
    }
    if mean_rnd_loss is not None:
      mean_rnd_loss /= num_updates

    self.storage.clear()
    loss_dict = {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
      **{f"pie_{name}": value for name, value in mean_auxiliary.items()},
    }
    if mean_rnd_loss is not None:
      loss_dict["rnd"] = mean_rnd_loss
    loss_dict.update({key: value / num_updates for key, value in mean_extra_metrics.items()})
    if self.mirror_loss_coef > 0:
      loss_dict["mirror"] = mean_mirror_loss / num_updates
    return loss_dict

  def _compute_auxiliary_loss(self, batch_size: int, batch_index: int):
    """Optional training-only objective; ordinary PIE has no extra loss."""
    return torch.zeros((), device=self.device), {}

  def _after_auxiliary_update(self) -> None:
    """Optional state update after optimization (e.g. AMP normalization)."""
