"""Compare CartPole trajectories with controlled starts and a shared clock.

The supplied recorder produces separate MP4s without a seed or explicit-start
argument. Matched starts and times prevent reset differences from obscuring
policy differences in the notebook's illustrations. These players do not
replace the supplied quantitative evaluator or the standard videos in Task 3D.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

from train import policy_action, reset_cartpole
from policy import expert_policy


def comparison_player(policies, *, seed=10_000, initial_state=None, frame_stride=4,
                      columns=3, title='Same initial state, same simulation clock'):
    """Compare named policies in a single HTML player with one time slider.

    Every panel resets to the same state. A finished episode freezes at its
    last frame and is marked TERMINATED or TIME LIMIT; it is never stepped
    again. Starts are initialized by train.reset_cartpole.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib import rc_context
    from IPython.display import HTML
    from PIL import Image

    if not policies or frame_stride < 1 or columns < 1:
        raise ValueError('Provide policies and positive frame_stride and columns')
    rollouts = []
    for name, actor in policies.items():
        frames, steps = [], []
        act = policy_action(actor)
        with gym.make('CartPole-v1', render_mode='rgb_array') as env:
            obs, _ = reset_cartpole(env, seed=seed, initial_state=initial_state)
            start = obs.copy()
            tau = env.unwrapped.tau

            def capture(step):
                frames.append(np.asarray(Image.fromarray(env.render()).resize((360, 240))))
                steps.append(step)

            capture(0)
            for step in range(1, env.spec.max_episode_steps + 1):
                obs, _, terminated, truncated, _ = env.step(act(obs))
                if step % frame_stride == 0 or terminated or truncated:
                    capture(step)
                if terminated or truncated:
                    break
            rollouts.append(dict(name=name, frames=frames, steps=np.array(steps),
                                 end=step, status='TERMINATED' if terminated else 'TIME LIMIT'))

    columns = min(columns, len(rollouts))
    rows = (len(rollouts) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.3*columns, 3.3*rows),
                             squeeze=False, layout='constrained')
    artists = []
    for ax, rollout in zip(axes.flat, rollouts):
        picture = ax.imshow(rollout['frames'][0])
        ax.axis('off')
        label = ax.set_title('', fontsize=10)
        artists.append((picture, label))
    for ax in list(axes.flat)[len(rollouts):]:
        ax.axis('off')
    clock = fig.suptitle('', fontsize=11)
    # Live panels use the same simulation steps. Ended panels retain their
    # exact terminal frame, even when termination falls between slider ticks.
    last_step = max(r['end'] for r in rollouts)
    timeline = list(range(0, last_step + 1, frame_stride))
    if timeline[-1] != last_step:
        timeline.append(last_step)

    def update(index):
        step = timeline[index]
        clock.set_text(f'{title}\nt = {step*tau:.2f} s | '
                       f's0 = ({start[0]:.3f}, {start[1]:.3f}, '
                       f'{np.rad2deg(start[2]):.2f}°, {start[3]:.3f})')
        for r, (picture, label) in zip(rollouts, artists):
            frame = np.searchsorted(r['steps'], step, side='right') - 1
            picture.set_data(r['frames'][frame])
            state = 'running' if step < r['end'] else r['status']
            label.set_text(f"{r['name']}\n{state} | episode: {r['end']} steps")
        return [clock, *(item for pair in artists for item in pair)]

    animation = FuncAnimation(fig, update, frames=len(timeline),
                              interval=1000*tau*frame_stride, blit=False)
    with rc_context({'animation.embed_limit': 100}):
        html = animation.to_jshtml(default_mode='once')
    plt.close(fig)
    return HTML(html)


def episode_player(policy, *, seed=10_000, initial_state=None, frame_stride=4, title='CartPole'):
    """Single-policy player, with the same reset and timing as a comparison."""
    return comparison_player({title: policy}, seed=seed, initial_state=initial_state,
                             frame_stride=frame_stride, columns=1, title=title)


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
