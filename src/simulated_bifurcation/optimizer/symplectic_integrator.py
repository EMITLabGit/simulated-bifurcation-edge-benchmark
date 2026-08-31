from typing import Callable, Tuple, Optional, Literal

import torch
from numpy import minimum

from ..core.tensor_bearer import TensorBearer


NoiseProfile = Literal["linear", "exponential", "gaussian"]
NoiseDistribution = Literal["uniform_signed", "uniform_positive"]

class SymplecticIntegrator(TensorBearer):
    """
    Simulates the evolution of spins' momentum and position following the Hamiltonian quantum mechanics equations that
    drive the Simulated Bifurcation (SB) algorithm.
    """

    def __init__(
        self,
        n_oscillators: int,
        time_step: float,
        pressure_slope: float,
        heat_coefficient: float,
        activation_function: Callable[[torch.Tensor], torch.Tensor],
        heat: bool,
        quadratic_tensor: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        # Added
        self_coupling_coefficient: float = 1.0,
        adjacency_coupling_coefficient: float = 1.0,
        noise: bool = True,
        zeta0: float = 1.0,
        noise_profile: NoiseProfile = "linear",
        noise_distribution: NoiseDistribution = "uniform_signed",
        decay_steps: int = 4,
        decay_stride: int = 4,              # advance decay clock every N integrator steps
        reset_period: int = 0,              # 0 means no reset
        gaussian_sigma: Optional[float] = None,  # if None, derived from decay_steps
        zeta_min: float = 0.06,              # floor if you want non-zero tail
        
        # optional custom schedule hook
        custom_zeta: Optional[Callable[[int], float]] = None,
    ):
        super().__init__(dtype=dtype, device=device)
        n_spins = quadratic_tensor.shape[0]
        self.position = self.init_oscillator((n_spins, n_oscillators))
        self.momentum = self.init_oscillator((n_spins, n_oscillators))
        self.time_step = time_step
        self.pressure_slope = pressure_slope
        self.heat_coefficient = heat_coefficient
        self.activation_function = activation_function
        self.heat = heat
        self.quadratic_tensor = self._cast_tensor(quadratic_tensor)

        # Compute quadratic scale parameter in FP32 to avoid precision loss
        quadratic_scale_parameter_fp32 = adjacency_coupling_coefficient * (
            0.5 * (n_spins - 1) ** 0.5 / (torch.sqrt(torch.sum(quadratic_tensor.to(torch.float32)**2).to(torch.float32)))
        )
        quadratic_scale_parameter_fp32 = torch.clamp(quadratic_scale_parameter_fp32, min=1e-6)

        # int8: keep in FP32 — casting to int8 zeroes it out (values like 0.003 → 0)
        if dtype == torch.int8:
            self.quadratic_scale_parameter = quadratic_scale_parameter_fp32
        else:
            self.quadratic_scale_parameter = quadratic_scale_parameter_fp32.to(self.dtype)
        # quadratic_scale_parameter lives on the device; converting it to a
        # Python scalar inside the integration loop forces a GPU->CPU sync
        # every step. Convert once here instead. The alpha product goes through
        # a tensor op first so its rounding matches the per-step original.
        self.quadratic_scale_scalar = float(self.quadratic_scale_parameter)
        self.time_step_scale_scalar = float(time_step * self.quadratic_scale_parameter)

#         self.quadratic_scale_parameter = adjacency_coupling_coefficient * (
#             0.5 * (n_spins - 1) ** 0.5 / (torch.sqrt(torch.sum(quadratic_tensor**2)))
#         )
        self.step = 0
        # Added
        self.self_coupling_coefficient = -1.0 * self_coupling_coefficient
        self.adjacency_coupling_coefficient = adjacency_coupling_coefficient
        self.noise = bool(noise)
        self.zeta0 = float(zeta0)
        self.noise_profile = noise_profile
        self.noise_distribution = noise_distribution
        self.decay_steps = int(max(1, decay_steps))
        self.decay_stride = int(max(1, decay_stride))
        self.reset_period = int(max(0, reset_period))
        self.zeta_min = float(max(0.0, zeta_min))
        self.custom_zeta = custom_zeta
        if gaussian_sigma is None:
            self.gaussian_sigma = float(self.decay_steps / 3.0)
        else:
            self.gaussian_sigma = float(max(1e-9, gaussian_sigma))

        # Fixed-point int8 state: represents [-1, 1] scaled by 2^shift = 64
        if dtype == torch.int8:
            self.shift = 6
            self.scaling = float(2 ** self.shift)        # 64.0
            self.maxint = 2 ** self.shift                # 64
            self.minint = -(2 ** self.shift)             # -64
            pos_fp32 = 2.0 * torch.rand((n_spins, n_oscillators), device=self.device) - 1.0
            mom_fp32 = 2.0 * torch.rand((n_spins, n_oscillators), device=self.device) - 1.0
            self.position_q = torch.clamp(
                (pos_fp32 * self.scaling).round(), self.minint, self.maxint
            ).to(torch.int8)
            self.momentum_q = torch.clamp(
                (mom_fp32 * self.scaling).round(), self.minint, self.maxint
            ).to(torch.int8)
            self.time_step_q = int(self.time_step * self.scaling)
            self.self_coupling_coefficient_q = int(self.self_coupling_coefficient * self.scaling)
            # precomputed combined scale: (dt * alpha) in fixed-point, renormalized by shift
            self.momentum_scale = (self.time_step_q * self.self_coupling_coefficient_q) >> self.shift
            # scratch buffers reused by the fixed-point updates every step so
            # the loop launches no allocations
            self._scratch_i32 = torch.empty_like(self.position_q, dtype=torch.int32)
            self._scratch_i8 = torch.empty_like(self.position_q)
            # the coupling matrix is constant; keep the float copy used by the
            # matmul (int8 matmul is unsupported) instead of casting per step
            self._quadratic_tensor_f = self.quadratic_tensor.float()

    def init_oscillator(self, shape: Tuple[int, int]) -> torch.Tensor:

        init_fp32 = 2.0 * torch.rand(size=shape, device=self.device, dtype=torch.float32) - 1.0

        return init_fp32.to(self.dtype)


    def position_update(self) -> None:
        torch.add(self.position, self.momentum, alpha=self.time_step, out=self.position)

    def position_update_q(self) -> None:
        # widen to int32 before the multiply: momentum_q (int8) * time_step_q can
        # exceed int8 range and wrap around, corrupting the position update.
        self._scratch_i32.copy_(self.momentum_q).mul_(self.time_step_q).__irshift__(self.shift)
        self._scratch_i8.copy_(self._scratch_i32)
        self.position_q.add_(self._scratch_i8)

    def momentum_update(self) -> None:
        torch.add(
            self.momentum,
            self.position,
            alpha=self.time_step * self.self_coupling_coefficient,
            out=self.momentum,
        )

    def momentum_update_q(self) -> None:
        # widen to int32: position_q (int8) * momentum_scale overflows int8
        # (e.g. 64 * -3 = -192 wraps to +64), flipping the self-coupling force.
        self._scratch_i32.copy_(self.position_q).mul_(self.momentum_scale).__irshift__(self.shift)
        self._scratch_i8.copy_(self._scratch_i32)
        self.momentum_q.add_(self._scratch_i8)

    def quadratic_momentum_update(self) -> None:
        # alpha must be a host scalar: a device tensor here would be converted
        # to a Scalar inside addmm, syncing GPU->CPU on every step
        self.momentum = torch.addmm(
            self.momentum,
            self.quadratic_tensor,
            self.activation_function(self.position),
            alpha=self.time_step_scale_scalar,
        )

    def quadratic_momentum_update_q(self) -> None:
        # activation on the raw fixed-point values; the /scaling dequantize and
        # the *scaling requantize are powers of two that cancel exactly, so
        # folding them out is bit-identical and saves two kernels per step
        activated = self.activation_function(self.position_q).float()
        out_fp32 = torch.matmul(self._quadratic_tensor_f, activated)
        out_q = (out_fp32 * self.time_step * self.quadratic_scale_scalar).to(torch.int8)
        torch.add(self.momentum_q, out_q, out=self.momentum_q)

    def simulate_inelastic_walls(self) -> None:
        # masked_fill_ instead of boolean-index assignment: the latter goes
        # through nonzero(), which syncs GPU->CPU on every step
        self.momentum.masked_fill_(torch.abs(self.position) > 1.0, 0.0)
        torch.clip(self.position, -1.0, 1.0, out=self.position)

    def simulate_inelastic_walls_q(self) -> None:
        self.momentum_q.masked_fill_(torch.abs(self.position_q) > self.maxint, 0)
        torch.clip(self.position_q, self.minint, self.maxint, out=self.position_q)

    def simulate_heating(self, momentum_copy: torch.Tensor) -> None:
        torch.add(
            self.momentum,
            momentum_copy,
            alpha=self.time_step * self.heat_coefficient,
            out=self.momentum,
        )

    def get_current_pressure(self) -> float:
        return minimum(self.time_step * self.step * self.pressure_slope, 1.0)

    def sample_spins(self) -> torch.Tensor:
        # int8: read from fixed-point position_q, not stale float position
        pos = self.position_q.float() if self.dtype == torch.int8 else self.position
        return torch.where(pos >= 0.0, 1.0, -1.0).to(self.dtype)
    
    #Added/Changed
    def local_step(self) -> int:
        """
        Step index within the current reset window, after applying decay_stride.
        - reset_period is in *integrator steps*.
        - decay_stride controls how often the decay clock advances.
        """
        s = self.step
        if self.reset_period > 0:
            s = s % self.reset_period
        return s // self.decay_stride

    def zeta_at(self, local_step: int) -> float:
        """
        Returns noise amplitude (python float) for a given local step.

        Interpretation:
        - decay_steps is the length of the decay window in *local_step units*.
        - If local_step >= decay_steps, schedule is at the floor (zeta_min).
        """
        # Custom schedule hook (highest priority)
        if self.custom_zeta is not None:
            z = float(self.custom_zeta(local_step))
            return max(self.zeta_min, z)

        # Clamp window progress
        if local_step <= 0:
            return max(self.zeta_min, self.zeta0)

        if local_step >= self.decay_steps:
            return self.zeta_min

        # Normalized progress in (0,1)
        # Use (decay_steps - 1) so linear hits exactly 0 at the last step if desired.
        denom = float(max(1, self.decay_steps - 1))
        p = float(local_step) / denom  # p in (0,1)

        if self.noise_profile == "linear":
            # zeta = zeta0*(1-p) => reaches ~0 at end of window
            z = self.zeta0 * (1.0 - p)
        elif self.noise_profile == "exponential":
            # Choose a form where decay_steps controls "how far" we decay within a window.
            # If you want z(decay_steps-1) = zeta0*exp(-k), set exp_k (k) and derive.
            # Here: z = zeta0*exp(-p*k) with k=5 => ~0.67% at end.
            k = 5.0
            z = self.zeta0 * float(torch.exp(torch.tensor(-k * p)).item())
        elif self.noise_profile == "gaussian":
            # Gaussian envelope in normalized time.
            # sigma_norm controls width in normalized units.
            # Default sigma_norm chosen so z(end) ~ exp(-4.5)=~1.1%
            sigma_norm = 1.0 / 3.0 if self.gaussian_sigma is None else float(self.gaussian_sigma)
            # avoid divide by zero
            sigma_norm = max(1e-9, sigma_norm)
            z = self.zeta0 * float(torch.exp(torch.tensor(-0.5 * (p / sigma_norm) ** 2)).item())
        else:
            raise ValueError(f"Unknown noise_profile={self.noise_profile}")

        return max(self.zeta_min, z)
    
    def stochastic_momentum_update(self) -> None:
        local_step = self.local_step()
        zeta = self.zeta_at(local_step)
        if zeta <= 0.0:
            return

        if self.noise_distribution == "uniform_positive":
            # Adds noise in [0, zeta)
            u = torch.rand_like(self.momentum)  # [0,1)
            torch.add(self.momentum, u, alpha=zeta, out=self.momentum)

        elif self.noise_distribution == "uniform_signed":
            # Adds noise in [-zeta, zeta)
            u = 2.0 * torch.rand_like(self.momentum) - 1.0
            torch.add(self.momentum, u, alpha=zeta, out=self.momentum)

        else:
            raise ValueError(f"Unknown noise_distribution={self.noise_distribution}")

    def integration_step(self) -> None:

        if self.dtype == torch.int8:
            self.momentum_update_q()
            self.quadratic_momentum_update_q()
            self.position_update_q()
            self.simulate_inelastic_walls_q()
        else:
            if self.heat:
                momentum_copy = self.momentum.clone()

            self.momentum_update()
            self.quadratic_momentum_update()

            if self.noise and (self.zeta0 != 0.0):
                self.stochastic_momentum_update()

            self.position_update()
            self.simulate_inelastic_walls()

            if self.heat:
                self.simulate_heating(momentum_copy)

        self.step += 1

        # Print position and momentum after each step
#        print(f"Step {self.step} Position: ", self.position)
#        print(f"Step {self.step} Momentum: ", self.momentum)


