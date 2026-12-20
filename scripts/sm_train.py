"""D1: SuperMimic training loop for MyoHandPourEnv.

Follows the official SuperMimicRunner (supermimic @7e94b07,
runners/supermimic_runner.py):

  every env step (collection)
    actor (deterministic, no noise; official 7e94b07 "Drop the action noise")
    acts in the real mujoco_warp envs on tanh(a); the row (pre-step state,
    frame, steps since reset, raw action, applied u, done flags, forces after
    the step) goes into the replay buffer (1000 rows per env); the actor obs
    normalizer and the world-model normalizers update from this step's data;
    the return sampler records the step and, every 20 steps, updates the
    reset distribution the env draws start frames from
  Ratio(num_envs / wm_batches / wm_batch / wm_horizon * replay_ratio) times per
  env step:
    world-model update: wm_batches x (wm_batch windows of wm_horizon rows),
    Bryson state loss + detached force-head loss, Adam + Muon, clip 1.0
    policy update: one C3 actor-critic update in the imagined env

Ours on top of the official loop:
  - periodic real-env evaluation from frame 0 (deterministic, its own envs),
    checkpoint 'best' on (success rate, return per step), strict >
  - optional world-model warm start (--wm-init), official default is scratch
  - TensorBoard logging instead of W&B

Run with O3's env/reward flags plus the pad force obs (MYOHAND_OBS_PADF=1).
MYOHAND_RANDOM_START must not be set: start frames come from the sampler.
"""
import argparse
import collections
import os
import sys
import time

import torch
import torch.nn as nn
import warp as wp

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)
from envs.mjwarp_myohand_env import MyoHandPourEnv  # noqa: E402
from lib.sm.actor_critic import SMActor  # noqa: E402
from lib.sm.actuation import Actuation, params_from_env  # noqa: E402
from lib.sm.buffer import FieldSpec, ReplayBuffer  # noqa: E402
from lib.sm.contact import PadForce  # noqa: E402
from lib.sm.learner import ActorCriticLearner, LearnerCfg, SMCriticWM  # noqa: E402
from lib.sm.reset_sampling import ReturnSampler, ReturnSamplerCfg  # noqa: E402
from lib.sm.state import get_state, layout_of  # noqa: E402
from lib.sm.task import TorchTask, scale_factor_at  # noqa: E402
from lib.sm.wm_env import ImaginedEnv  # noqa: E402
from lib.sm.world_model import (Dynamics, MyoPourRep, ObsHead, build_optimizers, forces30,  # noqa: E402
                                layout_from_env, rollout, state_loss)


class Ratio:
    """Official Ratio: how many updates are due at env step `step`."""

    def __init__(self, ratio):
        self._ratio = ratio
        self._prev = None

    def __call__(self, step):
        if self._ratio == 0:
            return 0
        if self._ratio < 0:
            return 1
        if self._prev is None:
            self._prev = step
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


class WorldModelLearner:
    """Official WorldModelLearner on our MyoPourRep + force head (head_detach)."""

    def __init__(self, dyn, head, rep, lr, num_batches, batch_size, horizon, obs_weight=1.0):
        self.dyn, self.head, self.rep = dyn, head, rep
        self.num_batches, self.batch_size, self.horizon = num_batches, batch_size, horizon
        self.obs_weight = obs_weight
        self.params = list(dyn.parameters()) + list(head.parameters())
        self.opts = build_optimizers(nn.ModuleList([dyn, head]), lr)

    @torch.no_grad()
    def update_normalization(self, state, u, tip20, pad20):
        f = self.rep.features(self.rep.from_full(state))
        self.dyn.state_normalizer.update(f)
        self.dyn.action_normalizer.update(u)
        self.head.update_stats(f, forces30(tip20, pad20), u)

    def update(self, buf, gen):
        self.dyn.train()
        self.head.train()
        for p in self.params:
            p.requires_grad_(True)
        logs = collections.defaultdict(float)
        for _ in range(self.num_batches):
            e, idx = buf.sample_indices(self.horizon, self.batch_size, generator=gen)
            w = {k: buf[k][e[:, None], idx] for k in ("state", "u", "next_tip_force", "next_pad_force")}
            S = w["state"]
            s0 = self.rep.from_full(S[:, 0])
            gt = self.rep.from_full(S[:, 1:])
            pred = rollout(self.dyn, s0, w["u"][:, :-1], gt["act"])
            loss, groups = state_loss(self.rep, pred, gt)
            tg30 = forces30(w["next_tip_force"][:, :-1], w["next_pad_force"][:, :-1])
            o_loss = self.head.loss({k: v.detach() for k, v in pred.items()}, tg30, w["u"][:, :-1])
            total = loss + self.obs_weight * o_loss
            for o in self.opts:
                o.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0)
            for o in self.opts:
                o.step()
            logs["wm/state_loss"] += loss.detach() / self.num_batches
            logs["wm/force_loss"] += o_loss.detach() / self.num_batches
            for k, v in groups.items():
                logs[f"wm/{k}"] += v.detach() / self.num_batches
        return logs


def step_rows(env, pad_force, tip_ids):
    """Forces and applied action after env.step (sm_collect.py conventions)."""
    ctrl = wp.to_torch(env.data.ctrl).float()
    u = torch.cat([env._wrist_force, env._wrist_torque, ctrl], -1)
    pad_obs, _ = pad_force(env)
    cf = wp.to_torch(env.data.cfrc_ext)[:, tip_ids, 3:6].float()
    tip = torch.cat([cf, cf.norm(dim=-1, keepdim=True)], -1).reshape(env.num_envs, 20)
    return u, tip, pad_obs


@torch.no_grad()
def evaluate(eval_env, actor, max_steps):
    """Deterministic, frame-0 starts, one episode per env."""
    obs = eval_env.reset()
    n = eval_env.num_envs
    dev = eval_env.device
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    success = torch.zeros_like(done)
    length = torch.zeros(n, device=dev)
    ret = torch.zeros(n, device=dev)
    for _ in range(max_steps):
        obs, r, d, info = eval_env.step(torch.tanh(actor(obs["obs"])))
        alive = ~done
        ret += r.float() * alive
        length += alive.float()
        term, trunc = eval_env.failure_buf_, eval_env.success_buf_
        new = alive & (term | trunc)
        success |= new & trunc & ~term
        done |= new
        if bool(done.all()):
            break
        obs, _ = eval_env.reset_done()
    return {"eval/success": success.float().mean().item(), "eval/length": length.mean().item(),
            "eval/return_per_step": (ret / length.clamp(min=1)).mean().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--buffer-size", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=1_000_000, help="env steps (collection iterations)")
    p.add_argument("--replay-ratio", type=float, default=16)
    p.add_argument("--wm-batches", type=int, default=10)
    p.add_argument("--wm-batch", type=int, default=2048)
    p.add_argument("--wm-horizon", type=int, default=8)
    p.add_argument("--wm-hidden", default="2048,2048,2048")
    p.add_argument("--wm-init", default="", help="warm-start the world model + force head from a B3 checkpoint")
    p.add_argument("--policy-batch", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--softness", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the task step and the actor")
    p.add_argument("--eval-envs", type=int, default=64, help="0 disables real-env evaluation")
    p.add_argument("--eval-every", type=int, default=200, help="policy updates between evaluations")
    p.add_argument("--log-every", type=int, default=50, help="env steps between log lines")
    p.add_argument("--save-every", type=int, default=500, help="policy updates between 'last' checkpoints")
    p.add_argument("--resume", default="", help="checkpoint to load actor/critic/world model/sampler from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)
    # one compiled graph per shape/grad mode (512 collect, 64 eval, policy batch, grad on/off):
    # the default limit of 8 recompiles silently falls back to eager
    for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, 64)
    flags = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MYOHAND_")}
    print("MYOHAND flags:", flags)
    assert os.environ.get("MYOHAND_OBS_PADF") == "1", "train with MYOHAND_OBS_PADF=1"
    assert os.environ.get("MYOHAND_RANDOM_START", "0") != "1", "start frames come from the return sampler; unset MYOHAND_RANDOM_START"

    run_dir = os.path.join(repo_root, "runs_sm", f"{args.experiment}__{time.strftime('%m-%d-%H-%M-%S')}")
    os.makedirs(run_dir, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(os.path.join(run_dir, "summaries"))
    print(f"run dir {run_dir}")

    # ---------- envs, task ----------
    env = MyoHandPourEnv(num_envs=args.num_envs, device=dev)
    env.reset()
    env.step(torch.zeros(args.num_envs, env.action_space.shape[0], device=dev))  # TorchTask reads tables built on the first step
    task = TorchTask(env)
    if args.compile:
        task.compile()
    eval_env = MyoHandPourEnv(num_envs=args.eval_envs, device=dev) if args.eval_envs > 0 else None
    obs_dims = {k: v.shape[0] for k, v in env.observation_space.spaces.items()}
    A = env.action_space.shape[0]
    nu = int(env.mj_model.nu)
    L = layout_of(env)
    pad_force = PadForce(env)
    tip_ids = torch.as_tensor(env.tip_body_ids, device=dev, dtype=torch.long)
    r_max = task.max_step_reward

    # ---------- world model ----------
    lay = layout_from_env(env)
    rep = MyoPourRep(lay, dev)
    dyn = Dynamics(rep, 6 + nu, tuple(int(h) for h in args.wm_hidden.split(","))).to(dev)
    head = ObsHead(rep, u_dim=6 + nu).to(dev)
    if args.wm_init:
        ck = torch.load(args.wm_init, weights_only=False, map_location=dev)
        dyn.load_state_dict(ck["model"])
        head.load_state_dict(ck["head"])
        print(f"world model warm start from {args.wm_init}")
    wm_learner = WorldModelLearner(dyn, head, rep, args.lr, args.wm_batches, args.wm_batch, args.wm_horizon)

    # ---------- buffer ----------
    schema = {
        "state": FieldSpec(L.dim), "frame": FieldSpec(dtype=torch.long), "steps": FieldSpec(dtype=torch.long),
        "action": FieldSpec(A), "u": FieldSpec(6 + nu),
        "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool),
        "reward": FieldSpec(), "next_tip_force": FieldSpec(20), "next_pad_force": FieldSpec(20),
    }
    buf = ReplayBuffer(schema, args.buffer_size, args.num_envs, device=dev)

    # ---------- actor, critic, imagined env, learner ----------
    actor = SMActor(obs_dims).to(dev)
    actor.grad_ckpt = args.grad_ckpt
    if args.compile:
        actor._forward = torch.compile(actor._forward, dynamic=False)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    ie = ImaginedEnv(dyn, head, Actuation(params_from_env(env), dev), task, rep, buf, args.policy_batch,
                     scale_factor=torch.tensor(scale_factor_at(env._tight_step), device=dev),
                     softness=args.softness, generator=gen)
    critic = SMCriticWM(rep.feat_dim, obs_dims["target"], task.seq_len).to(dev)
    cfg = LearnerCfg(lr=args.lr, batch_size=args.policy_batch, horizon=args.horizon, reward_scale=task.dt)
    learner = ActorCriticLearner(actor, critic, ie, cfg, r_max)

    # ---------- reset sampling ----------
    bin_count = int(task.seq_len // round(1.0 / task.dt)) + 1  # mjlab motion command: one bin per second
    sampler = ReturnSampler(ReturnSamplerCfg(), bin_count, task.seq_len, args.num_envs, r_max, device=dev)
    max_start = int(task.seq_len * 0.98) - 1
    env.start_frame_fn = lambda n: sampler.sample_frames(n, max_start)

    it0 = 0
    best = (-1.0, -float("inf"))
    if args.resume:
        ck = torch.load(args.resume, weights_only=False, map_location=dev)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        dyn.load_state_dict(ck["dyn"])
        head.load_state_dict(ck["head"])
        sampler.load_state_dict(ck["sampler"])
        best = tuple(ck.get("best", best))
        print(f"resumed from {args.resume} (policy update {ck.get('policy_updates')}, best {best})")

    print(f"obs {obs_dims} | actor {sum(q.numel() for q in actor.parameters()) / 1e6:.2f} M | "
          f"world model {sum(q.numel() for q in dyn.parameters()) / 1e6:.1f} M + head "
          f"{sum(q.numel() for q in head.parameters()) / 1e6:.2f} M | r_max {r_max:.2f} | bins {bin_count}")
    ratio = args.num_envs / args.wm_batches / args.wm_batch / args.wm_horizon * args.replay_ratio
    print(f"updates per env step {ratio:.4f} (one per {1 / ratio:.1f} env steps) | policy batch {args.policy_batch} "
          f"H {args.horizon} softness {args.softness}")

    def save(path, extra):
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "dyn": dyn.state_dict(),
                    "head": head.state_dict(), "layout": lay, "sampler": sampler.state_dict(), "best": best,
                    "flags": flags, "args": vars(args), "obs_dims": obs_dims, **extra}, path)

    # ---------- loop ----------
    should_train = Ratio(ratio)
    obs = env.reset()
    ep_ret = torch.zeros(args.num_envs, device=dev)
    recent = collections.deque(maxlen=200)  # (return, length, terminated)
    logs = {}
    n_policy = it0
    t_collect = t_wm = t_pol = 0.0
    t_log = time.time()
    for step in range(args.max_steps):
        t0 = time.time()
        with torch.no_grad():
            s, f = get_state(env)
            steps = env.running_progress_buf.clone()
            o = obs["obs"]
            actor.update_norm(o)
            a = actor(o)
            obs, r, d, info = env.step(torch.tanh(a))
            u, tip, pad = step_rows(env, pad_force, tip_ids)
            term = env.failure_buf_.clone()
            trunc = env.success_buf_.clone()
            buf.insert({"state": s, "frame": f, "steps": steps, "action": a, "u": u, "terminated": term,
                        "truncated": trunc, "reward": r.float(), "next_tip_force": tip, "next_pad_force": pad})
            wm_learner.update_normalization(s, u, tip, pad)
            sampler.record(f, r.float(), term & ~trunc, trunc, torch.zeros_like(term))
            ep_ret += r.float()
            done = term | trunc
            if bool(done.any()):
                for i in done.nonzero().flatten().tolist():
                    recent.append((ep_ret[i].item(), env.running_progress_buf[i].item(), bool(term[i])))
                ep_ret[done] = 0.0
            obs, _ = env.reset_done()
        t_collect += time.time() - t0

        for _ in range(should_train(step)):
            if buf.num_transitions < args.wm_horizon:
                continue
            t0 = time.time()
            logs.update(wm_learner.update(buf, gen))
            t_wm += time.time() - t0
            t0 = time.time()
            # in place on a tensor: a new python float each update would recompile the reward graph
            ie.scale_factor.fill_(scale_factor_at(env._tight_step))
            logs.update({f"policy/{k}": v for k, v in learner.update().items()})
            t_pol += time.time() - t0
            n_policy += 1
            if eval_env is not None and n_policy % args.eval_every == 0:
                ev = evaluate(eval_env, actor, task.seq_len + 10)
                for k, v in ev.items():
                    writer.add_scalar(k, v, n_policy)
                score = (ev["eval/success"], ev["eval/return_per_step"])
                tag = ""
                if score > best:
                    best = score
                    save(os.path.join(run_dir, "best.pth"), {"policy_updates": n_policy, "eval": ev})
                    tag = "  -> saved best.pth"
                print(f"[eval] update {n_policy}: success {ev['eval/success']:.3f}  length {ev['eval/length']:.0f}  "
                      f"return/step {ev['eval/return_per_step']:.3f}{tag}", flush=True)
            if n_policy % args.save_every == 0:
                save(os.path.join(run_dir, "last.pth"), {"policy_updates": n_policy})

        if (step + 1) % args.log_every == 0:
            el = time.time() - t_log
            vals = {k: float(v) for k, v in logs.items()}
            for k, v in vals.items():
                writer.add_scalar(k, v, step + 1)
            if recent:
                R = torch.tensor([x[0] for x in recent])
                Ln = torch.tensor([float(x[1]) for x in recent])
                fail = sum(x[2] for x in recent) / len(recent)
                writer.add_scalar("train/episode_return", R.mean().item(), step + 1)
                writer.add_scalar("train/episode_length", Ln.mean().item(), step + 1)
                writer.add_scalar("train/fail_rate", fail, step + 1)
                ep = f"ep len {Ln.mean():.0f} ret/step {(R / Ln.clamp(min=1)).mean():.2f} fail {fail:.2f}"
            else:
                ep = "no episodes yet"
            writer.add_scalar("sampler/start_bin_entropy",
                              -(sampler.weights * sampler.weights.clamp(min=1e-12).log()).sum().item(), step + 1)
            sps = args.log_every * args.num_envs / el
            print(f"step {step + 1:7d} | {ep} | updates {n_policy} | "
                  f"wm {vals.get('wm/state_loss', float('nan')):.3f} force {vals.get('wm/force_loss', float('nan')):.3f} | "
                  f"pol r/step {vals.get('policy/reward_per_step', float('nan')):.2f} surv {vals.get('policy/survival_end', float('nan')):.2f} "
                  f"EV {vals.get('policy/explained_var', float('nan')):+.2f} | "
                  f"{sps:.0f} env-steps/s (collect {t_collect:.0f}s wm {t_wm:.0f}s policy {t_pol:.0f}s)", flush=True)
            t_collect = t_wm = t_pol = 0.0
            t_log = time.time()

    save(os.path.join(run_dir, "last.pth"), {"policy_updates": n_policy})
    writer.close()


if __name__ == "__main__":
    main()
