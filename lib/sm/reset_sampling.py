"""Return-based reset sampling: port of the official ReturnSampler
(supermimic @7e94b07, runners/reset_sampling.py), unchanged in logic.

The demo timeline is cut into bins (official: the motion command's bins, one
per second of motion). ReturnSampler measures V[b], the discounted return the
policy earns from bin b on its own real rollouts, and turns it into the reset
distribution: a uniform explore share, a softmax focus on the bins with low
return, and a keep share on bins the focus has concentrated on.

Our env: a failure terminates (failure_buf), reaching the demo end truncates
(success_buf = clip end), and there is no separate time-out.
"""
from dataclasses import dataclass

import torch


@dataclass
class ReturnSamplerCfg:
    gamma: float = 0.99
    horizon: int = 20
    memory: int = 256
    steepness: float = 25.0
    explore: float = 0.5
    keep: float = 0.1


class ReturnSampler:
    def __init__(self, cfg, bin_count, frame_count, num_envs, max_step_reward, device="cpu"):
        assert 0.0 < cfg.gamma < 1.0
        assert cfg.explore + cfg.keep < 1.0
        self.cfg = cfg
        self.bin_count = bin_count
        self.frame_count = frame_count
        self.v_max = max_step_reward / (1.0 - cfg.gamma)
        self.value = torch.full((bin_count,), self.v_max, device=device)
        self.count = torch.zeros(bin_count, device=device)
        self.effort = torch.zeros(bin_count, dtype=torch.float64, device=device)
        shape = (num_envs, cfg.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=device)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0
        self.weights = torch.full((bin_count,), 1.0 / bin_count, device=device)

    def _bins(self, frames):
        return (frames * self.bin_count // self.frame_count).clamp(max=self.bin_count - 1)

    def record(self, frames, rewards, terminated, clip_end, timed_out):
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.cfg.horizon:
            return None
        self._step = 0
        self._update()
        self.weights = self._distribution()
        return self.weights

    def _dones(self):
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self):
        gamma = self.cfg.gamma
        next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self._terminated, 0.0,
            torch.where(self._clip_end, self.value.mean(), self.value[self._bins(next_frames)]))
        dones = self._dones()
        returns = torch.empty_like(self._rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.cfg.horizon)):
            next_return = torch.where(dones[:, t], next_value[:, t], next_return)
            returns[:, t] = self._rewards[:, t] + gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self):
        returns = self._returns()
        dones = self._dones()
        num_envs, horizon = dones.shape
        episode = torch.cumsum(dones.long(), dim=1) - dones.long()
        envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)
        keys, inverse, visits = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
        samples = torch.zeros(keys.numel(), device=returns.device)
        samples.scatter_add_(0, inverse, returns.reshape(-1))
        samples /= visits
        bins = keys % self.bin_count
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.cfg.memory) + new
        self.value = torch.where(new > 0, self.value + (total - new * self.value) / self.count, self.value)

    def _distribution(self):
        cfg = self.cfg
        focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
        self.effort += focus.double().square()
        keep = (self.effort / self.effort.sum()).float()
        explore = cfg.explore / self.bin_count
        return explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep

    def sample_frames(self, n, max_frame):
        """Reset frames: a bin from the distribution, then uniform inside it
        (the motion command's 'external' mode), capped like RANDOM_START."""
        b = torch.multinomial(self.weights, n, replacement=True)
        u = torch.rand(n, device=self.weights.device)
        f = ((b.float() + u) * self.frame_count / self.bin_count).long()
        return f.clamp(max=max_frame)

    def state_dict(self):
        return {"value": self.value, "count": self.count, "effort": self.effort, "weights": self.weights}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            getattr(self, k).copy_(v)
