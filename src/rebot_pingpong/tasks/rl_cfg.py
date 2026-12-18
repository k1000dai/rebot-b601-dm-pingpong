"""PPO runner configuration for reBot B601-DM ping-pong ball bouncing."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def rebot_b601_dm_pingpong_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.004,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="rebot_b601_dm_pingpong",
    # Keep training self-contained on the robot PC.  The currently supported
    # W&B client removed the start_method setting used by rsl_rl, whereas the
    # local TensorBoard writer needs no account or network service.
    logger="tensorboard",
    save_interval=100,
    num_steps_per_env=32,
    max_iterations=3_000,
  )


# Recurrent actor (2026-12-17). Why:
# - What the policy must adapt to is constant within an episode but unobservable in a
#   single frame: the paddle tilt in the gripper (the actor only sees the nominal
#   paddle), the camera's ball position bias, the latency. A memory lets the actor
#   infer them from how the past bounces went (implicit system identification).
# - GRU rather than LSTM: one state tensor (simpler hidden state handling on the
#   robot: reset / carry a single array), ~25 % fewer weights, and in our experience
#   at least as stable with PPO on short horizons.
# - 1 layer x 256: the quantities to infer are a handful of numbers (2 tilt angles,
#   3 bias components, latency), so depth is not needed; 256 is the rsl_rl default and
#   keeps the step cost on the robot CPU well below 1 ms (see benchmark_policy.py).
# - The MLP head after the GRU keeps the baseline's (256, 256, 128) so that the
#   comparison with the MLP policy changes only the memory.
# - The critic stays an MLP: it sees the true paddle / ball state (asymmetric
#   actor-critic), so it needs no memory to estimate the value.
RECURRENT_RNN_TYPE = "gru"
RECURRENT_RNN_HIDDEN_DIM = 256
RECURRENT_RNN_NUM_LAYERS = 1


def make_recurrent(
  cfg: RslRlOnPolicyRunnerCfg,
  rnn_type: str = RECURRENT_RNN_TYPE,
  rnn_hidden_dim: int = RECURRENT_RNN_HIDDEN_DIM,
  rnn_num_layers: int = RECURRENT_RNN_NUM_LAYERS,
) -> RslRlOnPolicyRunnerCfg:
  """Turn the actor of a PPO runner config into rsl_rl's RNNModel (in place)."""
  cfg.actor.class_name = "RNNModel"
  cfg.actor.rnn_type = rnn_type
  cfg.actor.rnn_hidden_dim = rnn_hidden_dim
  cfg.actor.rnn_num_layers = rnn_num_layers
  return cfg
