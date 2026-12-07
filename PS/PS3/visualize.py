"""Record CartPole episodes using Gymnasium's renderer."""

from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

from eval import policy_action
from policy import expert_policy


def _record(policy, env_name, video_folder, episodes, max_steps, fps,
            seed, name_prefix, file_format):
    if episodes < 1 or max_steps < 1 or fps < 1:
        raise ValueError('Recording requires positive episodes, steps and FPS.')
    if file_format not in {'gif', 'mp4'}:
        raise ValueError('file_format must be gif or mp4.')

    folder = Path(video_folder)
    folder.mkdir(parents=True, exist_ok=True)
    act = policy_action(policy)
    env = gym.make(env_name, render_mode='rgb_array')
    lengths = []
    try:
        if file_format == 'mp4':
            env = RecordVideo(env, str(folder), episode_trigger=lambda episode: True,
                              name_prefix=name_prefix, fps=fps, disable_logger=True)
        else:
            from PIL import Image

            stride = max(1, round(env.metadata['render_fps'] / fps))
            frame_duration = round(1000 * stride / env.metadata['render_fps'])

            def frame():
                return Image.fromarray(env.render()).resize((360, 240), Image.Resampling.BILINEAR)

        for episode in range(episodes):
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            frames = [frame()] if file_format == 'gif' else None
            for step in range(1, max_steps + 1):
                obs, _, terminated, truncated, _ = env.step(act(obs))
                finished = terminated or truncated or step == max_steps
                if frames is not None and (step % stride == 0 or finished):
                    frames.append(frame())
                if finished:
                    break
            lengths.append(step)
            if frames is not None:
                filename = folder / f'{name_prefix}-episode-{episode}.gif'
                frames[0].save(filename, save_all=True, append_images=frames[1:],
                               duration=frame_duration, loop=0)
    finally:
        env.close()
    return lengths


def record_policy_episode(policy, env_name='CartPole-v1', video_folder='videos',
                          episodes=1, max_steps=500, fps=30, *, seed=None,
                          name_prefix='rl-video', file_format='mp4'):
    """Record rollouts of a learned network or an observation-to-action callable."""
    return _record(policy, env_name, video_folder, episodes, max_steps, fps,
                   seed, name_prefix, file_format)


def record_expert_episode(env_name='CartPole-v1', video_folder='videos',
                          max_steps=500, fps=30, *, seed=None,
                          name_prefix='rl-video', file_format='mp4'):
    """Record one rollout of the supplied feedback controller."""
    return _record(expert_policy, env_name, video_folder, 1, max_steps, fps,
                   seed, name_prefix, file_format)
