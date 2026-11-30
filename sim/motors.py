"""Imperfect hobby-servo model (Feetech STS-style) layered on SAPIEN's ideal PD drives.

Per episode (per joint): calibration offset, backlash/deadband width, speed limit.
Per control step: command jitter (white + slow drift), variable latency, target quantization,
and encoder noise/quantization on the state the policy sees.

Usage: ep.motor = MotorModel(seed, n=7, level=1.0); then ep.apply/ep.state route through it.
level scales every imperfection (0 = ideal, 1 = nominal guess, 2 = harsh). Values are guesses until
they are fitted from real AM-ARM200 logs (commanded vs read position); see fit notes in README."""
import numpy as np

TICK = 2 * np.pi / 4096                     # STS3215/3095 12-bit magnetic encoder
DT = 1 / 50                                 # control period


class MotorModel:
    def __init__(self, seed, n=7, level=1.0, grip_idx=6):
        r = np.random.default_rng(seed + 7_777_777); L = level; self.L = L; self.n = n; self.r = r
        d = np.radians
        self.offset = r.uniform(-d(1.5), d(1.5), n) * L          # zero-point calibration error
        self.backlash = r.uniform(d(0.3), d(1.5), n) * L         # gear play + position deadband (total width)
        self.vmax = r.uniform(3.0, 5.0, n) / max(L, 1.0)          # rad/s (~0.2 s/60deg loaded)
        self.sig_w = d(0.25) * L                                 # per-step command jitter
        self.sig_ou, self.tau_ou = d(0.6) * L, 0.5               # slow drift (load/temperature), OU process
        self.sig_enc = d(0.1) * L                                # encoder read noise
        self.extra_lat_p = 0.3 * min(L, 1.0)                     # chance a command arrives one step late
        self.grip_idx = grip_idx
        self.ou = np.zeros(n); self.out = None; self.prev_cmd = None; self.late = None

    def command(self, a):
        """Ideal target a -> what the servo actually tracks this step."""
        a = np.asarray(a, np.float64).copy()
        if self.L <= 0: return a
        if self.late is not None and self.r.random() < self.extra_lat_p: a, self.late = self.late, a   # bus hiccup: stale packet
        else: self.late = a.copy()
        a = np.round(a / TICK) * TICK                            # target quantization
        if self.out is None: self.out = a.copy()
        step = np.clip(a - self.out, -self.vmax * DT, self.vmax * DT); tgt = self.out + step   # speed limit
        h = self.backlash / 2                                    # play operator: output only moves once the command leaves the band
        self.out = np.clip(self.out, tgt - h, tgt + h)
        self.ou += -self.ou * DT / self.tau_ou + self.sig_ou * np.sqrt(2 * DT / self.tau_ou) * self.r.standard_normal(self.n)
        noise = self.r.normal(0, self.sig_w, self.n) + self.ou
        noise[self.grip_idx] *= 0.5
        return self.out + self.offset + noise

    def read(self, q):
        """True joint positions -> what the encoder reports (minus the calibration the robot believes in)."""
        q = np.asarray(q, np.float64)
        if self.L <= 0: return q.astype(np.float32)
        q = q - self.offset + self.r.normal(0, self.sig_enc, q.shape)
        return (np.round(q / TICK) * TICK).astype(np.float32)
