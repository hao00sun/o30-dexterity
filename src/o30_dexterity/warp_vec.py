"""Batched O30 rollouts with MuJoCo Warp and a shared SB3 policy."""

import mujoco_warp as mjw
import numpy as np
from stable_baselines3.common.vec_env import VecEnv
import warp as wp

from o30_dexterity.episodes import Episodes


@wp.kernel
def count_contacts(
    nacon: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    worlds: wp.array(dtype=int),
    prop_geoms: wp.array(dtype=int),
    floor: int,
    hand_count: wp.array(dtype=int),
    floor_count: wp.array(dtype=int),
):
    contact = wp.tid()
    if contact >= nacon[0]:
        return
    first, second = geoms[contact][0], geoms[contact][1]
    if first < 0 or second < 0:
        return
    other = int(-1)
    if prop_geoms[first] != 0:
        other = second
    elif prop_geoms[second] != 0:
        other = first
    if other == floor:
        wp.atomic_add(floor_count, worlds[contact], 1)
    elif other >= 0:
        wp.atomic_add(hand_count, worlds[contact], 1)


class WarpWorlds:
    def __init__(self, template, size, device, contact_capacity, constraint_capacity):
        self.template = template
        self.size = size
        self.device = wp.get_device(device)
        self.episodes = Episodes(template, size)
        self.home_pos = template.data.qpos.astype(np.float32)
        self.home_vel = template.data.qvel.astype(np.float32)
        self.home_ctrl = template.data.ctrl.astype(np.float32)
        self.rngs = [np.random.default_rng() for _ in range(size)]
        with wp.ScopedDevice(self.device):
            self.model = mjw.put_model(template.model)
            self.data = mjw.put_data(template.model, template.data, nworld=size,
                                     nconmax=contact_capacity, njmax=constraint_capacity)
            mask = np.zeros(template.model.ngeom, dtype=np.int32)
            mask[list(template.prop_geom_ids)] = 1
            self.prop_geoms = wp.array(mask, dtype=int, device=self.device)
            self.hand_count = wp.zeros(size, dtype=int, device=self.device)
            self.floor_count = wp.zeros(size, dtype=int, device=self.device)

    def prop_pose(self, qpos):
        start = self.template.prop_qpos
        return qpos[:, start:start + 7]

    def observe(self, qpos, qvel):
        env = self.template
        return self.episodes.observation(
            qpos[:, env.qpos_ids], qvel[:, env.qvel_ids], self.prop_pose(qpos),
            qvel[:, env.prop_dof:env.prop_dof + 6],
        )

    def reset(self, indices, qpos, qvel):
        if not len(indices):
            return
        mask = np.zeros(self.size, dtype=bool)
        mask[indices] = True
        qpos[indices] = self.home_pos
        qvel[indices] = self.home_vel
        ctrl = np.tile(self.home_ctrl, (len(indices), 1))
        self.episodes.reset(
            indices, self.prop_pose(qpos[indices]), ctrl[:, self.template.actuator_ids],
            [self.rngs[index] for index in indices],
        )
        with wp.ScopedDevice(self.device):
            mjw.reset_data(self.model, self.data, wp.array(mask, dtype=bool, device=self.device))
            self.data.qpos.assign(qpos)
            self.data.qvel.assign(qvel)

    def reset_all(self, seeds):
        self.rngs = [
            np.random.default_rng(seed) if seed is not None else rng
            for seed, rng in zip(seeds, self.rngs)
        ]
        qpos = np.empty((self.size, self.home_pos.size), dtype=np.float32)
        qvel = np.empty((self.size, self.home_vel.size), dtype=np.float32)
        self.reset(np.arange(self.size), qpos, qvel)
        return self.observe(qpos, qvel)

    def launch(self, action):
        self.action = action
        targets = self.episodes.control(action)
        ctrl = np.empty_like(targets, dtype=np.float32)
        ctrl[:, self.template.actuator_ids] = targets
        with wp.ScopedDevice(self.device):
            self.data.ctrl.assign(ctrl)
            for _ in range(self.template.substeps):
                mjw.step(self.model, self.data)
            mjw.forward(self.model, self.data)
            self.hand_count.zero_()
            self.floor_count.zero_()
            contact = self.data.contact
            wp.launch(
                count_contacts, dim=contact.geom.shape[0], device=self.device,
                inputs=[self.data.nacon, contact.geom, contact.worldid, self.prop_geoms,
                        self.template.floor_geom, self.hand_count, self.floor_count],
            )

    def collect(self):
        with wp.ScopedDevice(self.device):
            qpos = self.data.qpos.numpy().copy()
            qvel = self.data.qvel.numpy().copy()
            contacts = self.hand_count.numpy()
            floor = self.floor_count.numpy() > 0
            overflow = self.data.overflow.numpy()
        if (np.any(overflow) or not np.isfinite(qpos).all() or not np.isfinite(qvel).all()):
            raise RuntimeError(f"Warp world overflow or invalid state on {self.device}: {np.unique(overflow)}. "
                               "Inspect the physics and increase contact or constraint capacity if needed.")
        reward, terminated, truncated, metrics = self.episodes.transition(
            self.action, self.prop_pose(qpos), contacts, floor,
        )
        done = terminated | truncated
        indices = np.flatnonzero(done)
        infos = [
            {"task": self.template.task.name, "TimeLimit.truncated": bool(truncated[i]),
             **{key: values[i].item() for key, values in metrics.items()}}
            for i in range(self.size)
        ]
        if len(indices):
            terminal = self.observe(qpos, qvel)
            for i in indices:
                infos[i]["terminal_observation"] = terminal[i].copy()
            self.reset(indices, qpos, qvel)
        return self.observe(qpos, qvel), reward.astype(np.float32), done, infos


class WarpVecEnv(VecEnv):
    """Shard physics across devices and return ordered SB3 rollouts in one vector."""

    def __init__(self, template, num_envs, devices, contact_capacity=192, constraint_capacity=384):
        self.template = template
        if num_envs < len(devices):
            raise ValueError("Warp needs at least one world per device")
        self.shards = [
            WarpWorlds(template, len(indices), device, contact_capacity, constraint_capacity)
            for indices, device in zip(np.array_split(np.arange(num_envs), len(devices)), devices)
        ]
        super().__init__(num_envs, template.observation_space, template.action_space)

    def reset(self):
        observations = []
        start = 0
        for shard in self.shards:
            stop = start + shard.size
            observations.append(shard.reset_all(self._seeds[start:stop]))
            start = stop
        self.reset_infos = [{"task": self.template.task.name, "home": self.template.home}
                            for _ in range(self.num_envs)]
        self._reset_seeds()
        self._reset_options()
        return np.concatenate(observations)

    def step_async(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, *self.action_space.shape) or not np.isfinite(actions).all():
            raise ValueError("invalid batched O30 actions")
        start = 0
        for shard in self.shards:
            stop = start + shard.size
            shard.launch(actions[start:stop])
            start = stop

    def step_wait(self):
        results = [shard.collect() for shard in self.shards]
        obs, reward, done, infos = zip(*results)
        return np.concatenate(obs), np.concatenate(reward), np.concatenate(done), [
            info for group in infos for info in group
        ]

    def close(self):
        self.shards.clear()
        self.template.close()

    def get_attr(self, attr_name, indices=None):
        value = getattr(self.template, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("Configure shared O30 physics before creating the Warp vector")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("Individual Warp worlds do not expose Gymnasium methods")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
