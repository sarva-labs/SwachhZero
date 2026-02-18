"""Policy networks and Soft Actor-Critic agent for RL-based policy optimization.

Provides pure-PyTorch implementations of:

* :class:`PolicyNetwork` — Gaussian actor (continuous actions)
* :class:`ValueNetwork` — state-value baseline
* :class:`QNetwork` — twin Q-functions for SAC
* :class:`ReplayBuffer` — circular experience replay
* :class:`SACAgent` — full Soft Actor-Critic with automatic entropy tuning
* :class:`SACConfig` — Pydantic configuration dataclass
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger

__all__ = [
    "PolicyNetwork",
    "ValueNetwork",
    "QNetwork",
    "ReplayBuffer",
    "SACAgent",
    "SACConfig",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Numerical constants
# ---------------------------------------------------------------------------
LOG_STD_MIN: float = -20.0
LOG_STD_MAX: float = 2.0
EPS: float = 1e-6


# ---------------------------------------------------------------------------
# Helper: build MLP
# ---------------------------------------------------------------------------

def _build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: list[int],
    activation: type[nn.Module] = nn.ReLU,
    output_activation: type[nn.Module] | None = None,
) -> nn.Sequential:
    """Construct a multi-layer perceptron."""
    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    if output_activation is not None:
        layers.append(output_activation())
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Policy (Actor) network — Gaussian
# ---------------------------------------------------------------------------

class PolicyNetwork(nn.Module):
    """Gaussian policy network for continuous action spaces.

    Outputs *mean* and *log_std* of a diagonal Gaussian. Actions are
    squashed through ``tanh`` to lie in (-1, 1) and then rescaled.

    Parameters
    ----------
    state_dim:
        Dimensionality of the observation vector.
    action_dim:
        Dimensionality of the continuous action vector.
    hidden_dims:
        Sizes of hidden layers (default ``[256, 256]``).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        hidden_dims = hidden_dims or [256, 256]

        # shared trunk
        trunk_layers: list[nn.Module] = []
        prev = state_dim
        for h in hidden_dims:
            trunk_layers.append(nn.Linear(prev, h))
            trunk_layers.append(nn.ReLU())
            prev = h
        self.trunk = nn.Sequential(*trunk_layers)

        # separate heads for mean and log_std
        self.mean_head = nn.Linear(prev, action_dim)
        self.log_std_head = nn.Linear(prev, action_dim)

        self._init_weights()
        logger.info(
            "policy_network_init",
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
        )

    def _init_weights(self) -> None:
        """Orthogonal init for trunk, small uniform for heads."""
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        for head in (self.mean_head, self.log_std_head):
            nn.init.uniform_(head.weight, -3e-3, 3e-3)
            nn.init.zeros_(head.bias)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and clamped log_std.

        Returns
        -------
        mean : Tensor  (batch, action_dim)
        log_std : Tensor  (batch, action_dim)
        """
        h = self.trunk(state)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a *tanh-squashed* action and its log-probability.

        Returns
        -------
        action : Tensor  (batch, action_dim) in (-1, 1)
        log_prob : Tensor  (batch, 1)
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        # reparameterised sample
        x_t = normal.rsample()
        action = torch.tanh(x_t)
        # log prob with tanh correction (numerically stable)
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + EPS)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def evaluate(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-probability and entropy for a given (state, action) pair.

        ``action`` is expected **already squashed** (in (-1, 1)).

        Returns
        -------
        log_prob : Tensor (batch, 1)
        entropy : Tensor (batch, 1)
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        # invert tanh to recover pre-squash value
        x_t = torch.atanh(action.clamp(-1.0 + EPS, 1.0 - EPS))
        log_prob = normal.log_prob(x_t) - torch.log(1.0 - action.pow(2) + EPS)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        entropy = normal.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy


# ---------------------------------------------------------------------------
# Value network (state → scalar)
# ---------------------------------------------------------------------------

class ValueNetwork(nn.Module):
    """State-value function V(s).

    Parameters
    ----------
    state_dim:
        Dimensionality of the observation vector.
    hidden_dims:
        Sizes of hidden layers.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]
        self.net = _build_mlp(state_dim, 1, hidden_dims)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map state to scalar value estimate."""
        return self.net(state)


# ---------------------------------------------------------------------------
# Q-network (state, action) → scalar   (twin for SAC)
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Twin Q-function Q(s, a) for double Q-learning (SAC).

    Contains **two** independent Q-networks; :pymeth:`forward` returns
    both Q-values so the caller can take ``min``.

    Parameters
    ----------
    state_dim:
        Dimensionality of the observation vector.
    action_dim:
        Dimensionality of the action vector.
    hidden_dims:
        Sizes of hidden layers.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]
        self.q1 = _build_mlp(state_dim + action_dim, 1, hidden_dims)
        self.q2 = _build_mlp(state_dim + action_dim, 1, hidden_dims)
        self._init_weights()

    def _init_weights(self) -> None:
        for net in (self.q1, self.q2):
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute twin Q-values.

        Returns
        -------
        q1, q2 : Tensor (batch, 1)
        """
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-size circular experience replay buffer.

    Stores transitions as numpy arrays and converts to tensors on
    :pymeth:`sample`.

    Parameters
    ----------
    capacity:
        Maximum number of transitions stored.
    state_dim:
        Dimensionality of states.
    action_dim:
        Dimensionality of actions.
    """

    def __init__(self, capacity: int, state_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self._ptr: int = 0
        self._size: int = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store one transition."""
        idx = self._ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        """Sample a random mini-batch and return as tensors."""
        device = device or torch.device("cpu")
        idxs = np.random.randint(0, self._size, size=batch_size)
        return {
            "states": torch.as_tensor(self.states[idxs], device=device),
            "actions": torch.as_tensor(self.actions[idxs], device=device),
            "rewards": torch.as_tensor(self.rewards[idxs], device=device),
            "next_states": torch.as_tensor(self.next_states[idxs], device=device),
            "dones": torch.as_tensor(self.dones[idxs], device=device),
        }


# ---------------------------------------------------------------------------
# SAC configuration
# ---------------------------------------------------------------------------

class SACConfig(BaseModel):
    """Hyperparameter configuration for :class:`SACAgent`."""

    gamma: float = Field(0.99, description="Discount factor")
    tau: float = Field(0.005, description="Polyak averaging coefficient")
    alpha: float = Field(0.2, description="Initial entropy coefficient")
    lr_actor: float = Field(3e-4, description="Actor learning rate")
    lr_critic: float = Field(3e-4, description="Critic learning rate")
    lr_alpha: float = Field(3e-4, description="Alpha (entropy) learning rate")
    hidden_dims: list[int] = Field(
        default_factory=lambda: [256, 256],
        description="Hidden layer sizes for all networks",
    )
    buffer_size: int = Field(1_000_000, description="Replay buffer capacity")
    batch_size: int = Field(256, description="Training mini-batch size")
    warmup_steps: int = Field(1000, description="Random steps before training")
    auto_entropy: bool = Field(True, description="Automatic entropy tuning")
    gradient_clip: float = Field(1.0, description="Max gradient norm")


# ---------------------------------------------------------------------------
# Soft Actor-Critic agent
# ---------------------------------------------------------------------------

class SACAgent:
    """Soft Actor-Critic (Haarnoja et al., 2018) with automatic entropy tuning.

    Parameters
    ----------
    state_dim:
        Dimensionality of observations.
    action_dim:
        Dimensionality of continuous actions.
    config:
        Hyperparameter configuration.
    device:
        Torch device (``"cpu"`` or ``"cuda"``).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: SACConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config or SACConfig()
        self.device = torch.device(device)
        self.state_dim = state_dim
        self.action_dim = action_dim

        c = self.config

        # --- networks ---
        self.actor = PolicyNetwork(state_dim, action_dim, c.hidden_dims).to(self.device)
        self.critic = QNetwork(state_dim, action_dim, c.hidden_dims).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        # freeze target parameters
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # --- optimizers ---
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=c.lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=c.lr_critic)

        # --- entropy tuning ---
        self.target_entropy = -float(action_dim)
        if c.auto_entropy:
            self.log_alpha = torch.tensor(
                np.log(c.alpha), dtype=torch.float32, device=self.device, requires_grad=True
            )
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=c.lr_alpha)
        else:
            self.log_alpha = torch.tensor(
                np.log(c.alpha), dtype=torch.float32, device=self.device
            )
            self.alpha_optimizer = None

        # --- replay buffer ---
        self.buffer = ReplayBuffer(c.buffer_size, state_dim, action_dim)
        self._total_steps: int = 0

        logger.info(
            "sac_agent_init",
            state_dim=state_dim,
            action_dim=action_dim,
            device=str(self.device),
        )

    @property
    def alpha(self) -> torch.Tensor:
        """Current entropy temperature α."""
        return self.log_alpha.exp().detach()

    # -- action selection ----------------------------------------------------

    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Select an action given a *single* state (numpy).

        During warm-up, returns a random action.  Otherwise queries the
        actor network.

        Parameters
        ----------
        state:
            Observation vector (state_dim,).
        deterministic:
            If True, use the *mean* of the policy (no sampling).

        Returns
        -------
        action : ndarray (action_dim,) in (-1, 1)
        """
        if self._total_steps < self.config.warmup_steps and not deterministic:
            return np.random.uniform(-1.0, 1.0, size=self.action_dim).astype(np.float32)

        state_t = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(state_t)
                action = torch.tanh(mean)
            else:
                action, _ = self.actor.sample(state_t)

        return action.squeeze(0).cpu().numpy()

    # -- update --------------------------------------------------------------

    def update(self, batch: dict[str, torch.Tensor] | None = None) -> dict[str, float]:
        """Run one gradient step on actor, critic, and optionally alpha.

        If *batch* is ``None``, one is sampled from the replay buffer.

        Returns
        -------
        losses : dict
            ``critic_loss``, ``actor_loss``, ``alpha_loss``, ``alpha``.
        """
        c = self.config
        if batch is None:
            if len(self.buffer) < c.batch_size:
                return {}
            batch = self.buffer.sample(c.batch_size, device=self.device)

        states = batch["states"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_states = batch["next_states"]
        dones = batch["dones"]

        alpha = self.log_alpha.exp()

        # ---- critic update ----
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            q1_target, q2_target = self.critic_target(next_states, next_actions)
            q_target = torch.min(q1_target, q2_target) - alpha * next_log_probs
            td_target = rewards + c.gamma * (1.0 - dones) * q_target

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, td_target) + F.mse_loss(q2, td_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), c.gradient_clip)
        self.critic_optimizer.step()

        # ---- actor update ----
        new_actions, log_probs = self.actor.sample(states)
        q1_new, q2_new = self.critic(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (alpha.detach() * log_probs - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), c.gradient_clip)
        self.actor_optimizer.step()

        # ---- alpha update ----
        alpha_loss_val = 0.0
        if self.alpha_optimizer is not None:
            alpha_loss = -(
                self.log_alpha * (log_probs.detach() + self.target_entropy)
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_val = alpha_loss.item()

        # ---- soft target update ----
        self._soft_update()

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss_val,
            "alpha": alpha.item(),
        }

    def _soft_update(self) -> None:
        """Polyak-average critic parameters into target network."""
        tau = self.config.tau
        for p, p_targ in zip(
            self.critic.parameters(), self.critic_target.parameters(), strict=True
        ):
            p_targ.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    # -- convenience ---------------------------------------------------------

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a transition to the replay buffer and bump step counter."""
        self.buffer.add(state, action, reward, next_state, done)
        self._total_steps += 1

    def save(self, path: str) -> None:
        """Persist agent state to *path*."""
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha,
                "config": self.config.model_dump(),
                "total_steps": self._total_steps,
            },
            path,
        )
        logger.info("sac_agent_saved", path=path)

    @classmethod
    def load(
        cls,
        path: str,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
    ) -> SACAgent:
        """Restore an agent from a checkpoint."""
        data = torch.load(path, map_location=device, weights_only=False)
        config = SACConfig(**data["config"])
        agent = cls(state_dim, action_dim, config=config, device=device)
        agent.actor.load_state_dict(data["actor"])
        agent.critic.load_state_dict(data["critic"])
        agent.critic_target.load_state_dict(data["critic_target"])
        agent.log_alpha = data["log_alpha"].to(agent.device)
        if agent.alpha_optimizer is not None:
            agent.alpha_optimizer = torch.optim.Adam(
                [agent.log_alpha], lr=config.lr_alpha
            )
        agent._total_steps = data.get("total_steps", 0)
        logger.info("sac_agent_loaded", path=path)
        return agent

    def train_on_env(
        self,
        env: Any,
        total_steps: int = 100_000,
        eval_interval: int = 5_000,
        eval_episodes: int = 5,
    ) -> dict[str, list[float]]:
        """Convenience training loop over an environment.

        Parameters
        ----------
        env:
            Must expose ``reset()`` and ``step(action)`` compatible with
            :class:`~swachhzero.models.rl.environment.PlanetaryEnvironment`.
        total_steps:
            Total environment interactions.
        eval_interval:
            Steps between deterministic evaluations.
        eval_episodes:
            Number of episodes per evaluation.

        Returns
        -------
        history : dict
            Keys ``episode_rewards``, ``eval_rewards``, ``critic_losses``,
            ``actor_losses``.
        """
        history: dict[str, list[float]] = {
            "episode_rewards": [],
            "eval_rewards": [],
            "critic_losses": [],
            "actor_losses": [],
        }

        obs, _ = env.reset()
        episode_reward = 0.0
        c = self.config

        for step in range(1, total_steps + 1):
            action = self.select_action(obs)
            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = terminated or truncated
            self.store_transition(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_reward += reward

            # train
            if self._total_steps >= c.warmup_steps:
                losses = self.update()
                if losses:
                    history["critic_losses"].append(losses["critic_loss"])
                    history["actor_losses"].append(losses["actor_loss"])

            if done:
                history["episode_rewards"].append(episode_reward)
                obs, _ = env.reset()
                episode_reward = 0.0

            # evaluate
            if step % eval_interval == 0:
                avg = self._evaluate(env, eval_episodes)
                history["eval_rewards"].append(avg)
                logger.info(
                    "sac_eval",
                    step=step,
                    eval_reward=round(avg, 2),
                    alpha=round(self.alpha.item(), 4),
                )

        return history

    def _evaluate(self, env: Any, episodes: int) -> float:
        """Run deterministic evaluation episodes and return mean reward."""
        total = 0.0
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                action = self.select_action(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                done = terminated or truncated
            total += ep_reward
        return total / max(episodes, 1)
