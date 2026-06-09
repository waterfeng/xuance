import gymnasium as gym
import numpy as np
try:
    from gym_platform.envs.platform_env import PlatformEnv as GymPlatformEnv
    _HAS_GYM_PLATFORM = True
except ImportError:
    _HAS_GYM_PLATFORM = False


def _convert_space_to_gymnasium(space):
    """Convert a legacy gym Space to a gymnasium Space.

    gym_platform uses old ``gym.spaces`` which are incompatible with
    ``gymnasium.spaces.Tuple`` and other gymnasium APIs. This helper
    recursively converts the space tree.
    """
    import gym as old_gym
    if isinstance(space, old_gym.spaces.Box):
        return gym.spaces.Box(
            low=space.low, high=space.high, shape=space.shape, dtype=space.dtype
        )
    elif isinstance(space, old_gym.spaces.Discrete):
        return gym.spaces.Discrete(n=int(space.n))
    elif isinstance(space, old_gym.spaces.Tuple):
        return gym.spaces.Tuple(
            tuple(_convert_space_to_gymnasium(s) for s in space.spaces)
        )
    elif isinstance(space, old_gym.spaces.Dict):
        return gym.spaces.Dict(
            {k: _convert_space_to_gymnasium(v) for k, v in space.spaces.items()}
        )
    else:
        # Fallback: return as-is (may work for simple spaces)
        return space


class PlatformEnv:
    """
    The wrapper of gym-platform environment.
    Environment link: https://github.com/cycraig/gym-platform.git

    gym_platform uses the legacy gym.Env API, which is incompatible with
    gymnasium.make(). We bypass gym.make() and directly instantiate the
    environment, then manually wrap it with gymnasium's TimeLimit.

    Args:
        config: the configurations for the environment.
    """
    def __init__(self, config):
        super(PlatformEnv, self).__init__()
        if not _HAS_GYM_PLATFORM:
            raise ImportError(
                "gym_platform is not installed. Please install it via:\n"
                "  pip install git+https://github.com/cycraig/gym-platform.git\n"
                "Then copy the envs/ subpackage manually if needed:\n"
                "  cp -r <cloned_repo>/gym_platform/envs <site-packages>/gym_platform/"
            )
        self.env_id = config.env_id
        self.render_mode = config.render_mode
        self.max_episode_steps = config.max_episode_steps

        # Directly instantiate gym_platform's env (legacy gym.Env).
        raw_env = GymPlatformEnv()
        # Legacy gym reset doesn't accept seed; set it via seed() method if available
        if hasattr(raw_env, 'seed'):
            raw_env.seed(config.env_seed)
        raw_env.reset()
        # No TimeLimit wrapper needed: the training loop uses self.max_episode_steps
        # to handle episode truncation automatically.
        self.env = raw_env
        self.num_envs = 1

        # Expose observation/action spaces, converting from legacy gym to gymnasium.
        self.observation_space = _convert_space_to_gymnasium(raw_env.observation_space)
        self.action_space = _convert_space_to_gymnasium(raw_env.action_space)

    def close(self):
        """Close the environment."""
        self.env.close()

    def render(self, *args, **kwargs):
        return self.env.render()

    def reset(self):
        """Reset the environment."""
        return self.env.reset()

    def step(self, action):
        """Execute the actions and get next observations, rewards, and other information."""
        return self.env.step(action)
