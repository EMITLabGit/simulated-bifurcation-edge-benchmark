from typing import Dict, Optional, Literal

NoiseProfile = Literal["linear", "exponential", "gaussian"]
NoiseDistribution = Literal["uniform_signed", "uniform_positive"]


class Environment:
    def __init__(self) -> None:
        self.reset()

    def set_time_step(self, time_step: float):
        self.__check_float_else_throw(time_step)
        self.time_step = time_step

    def set_pressure_slope(self, pressure_slope: float):
        self.__check_float_else_throw(pressure_slope)
        self.pressure_slope = pressure_slope

    def set_heat_coefficient(self, heat_coefficient: float):
        self.__check_float_else_throw(heat_coefficient)
        self.heat_coefficient = heat_coefficient

    def set_noise(self, noise: bool):
        if not isinstance(noise, bool):
            raise TypeError(f"Expected a bool but got a {type(noise)}.")
        self.noise = noise

    def set_zeta0(self, zeta0: float):
        self.__check_float_else_throw(zeta0)
        self.zeta0 = zeta0

    def set_noise_profile(self, noise_profile: NoiseProfile):
        if noise_profile not in ("linear", "exponential", "gaussian"):
            raise ValueError(f"Unknown noise_profile={noise_profile}")
        self.noise_profile = noise_profile

    def set_decay_steps(self, decay_steps: int):
        if not isinstance(decay_steps, int):
            raise TypeError(f"Expected an int but got a {type(decay_steps)}.")
        if decay_steps < 1:
            raise ValueError("decay_steps must be >= 1")
        self.decay_steps = decay_steps

    def set_decay_stride(self, decay_stride: int):
        if not isinstance(decay_stride, int):
            raise TypeError(f"Expected an int but got a {type(decay_stride)}.")
        if decay_stride < 1:
            raise ValueError("decay_stride must be >= 1")
        self.decay_stride = decay_stride

    def set_reset_period(self, reset_period: int):
        if not isinstance(reset_period, int):
            raise TypeError(f"Expected an int but got a {type(reset_period)}.")
        if reset_period < 0:
            raise ValueError("reset_period must be >= 0")
        self.reset_period = reset_period

    def set_noise_distribution(self, noise_distribution: NoiseDistribution):
        if noise_distribution not in ("uniform_signed", "uniform_positive"):
            raise ValueError(f"Unknown noise_distribution={noise_distribution}")
        self.noise_distribution = noise_distribution

    def set_zeta_min(self, zeta_min: float):
        self.__check_float_else_throw(zeta_min)
        if zeta_min < 0.0:
            raise ValueError("zeta_min must be >= 0")
        self.zeta_min = zeta_min

    def set_self_coupling_coefficient(self, self_coupling_coefficient: float):
        self.__check_float_else_throw(self_coupling_coefficient)
        self.self_coupling_coefficient = self_coupling_coefficient

    def set_adjacency_coupling_coefficient(self, adjacency_coupling_coefficient: float):
        self.__check_float_else_throw(adjacency_coupling_coefficient)
        self.adjacency_coupling_coefficient = adjacency_coupling_coefficient


    def reset(self):
        """
        Sets the default values of the SB optimization variables.
        """
        self.time_step = 0.1
        self.pressure_slope = 0.01
        self.heat_coefficient = 0.06
        
        self.self_coupling_coefficient = 1.0
        self.adjacency_coupling_coefficient = 1.0
        # Noise defaults (OFF)
        self.noise = False
        self.zeta0 = 0.0
        self.noise_profile = "linear"
        self.decay_steps = 16
        self.decay_stride = 1
        self.reset_period = 0
        self.noise_distribution = "uniform_signed"
        self.zeta_min = 0.0

    def as_dict(self) -> Dict[str, object]:
        """
        Returns the values of the SB optimization variables as a dictionnary.
        """
        return {
            "time_step": self.time_step,
            "pressure_slope": self.pressure_slope,
            "heat_coefficient": self.heat_coefficient,

            "self_coupling_coefficient": self.self_coupling_coefficient,
            "adjacency_coupling_coefficient": self.adjacency_coupling_coefficient,
            # Noise
            "noise": self.noise,
            "zeta0": self.zeta0,
            "noise_profile": self.noise_profile,
            "decay_steps": self.decay_steps,
            "decay_stride": self.decay_stride,
            "reset_period": self.reset_period,
            "noise_distribution": self.noise_distribution,
            "zeta_min": self.zeta_min,
        }

    def __check_float_else_throw(self, value: float):
        if not isinstance(value, float):
            raise TypeError(f"Expected a float but got a {type(value)}.")


ENVIRONMENT = Environment()


def get_env() -> Dict[str, object]:
    """
    Returns the values of the quantum physical constants behind the
    Simulated Bifurcation algorithm.
    """
    return ENVIRONMENT.as_dict()


def set_env(
    *,
    time_step: Optional[float] = None,
    pressure_slope: Optional[float] = None,
    heat_coefficient: Optional[float] = None,

    self_coupling_coefficient: Optional[float] = None,
    adjacency_coupling_coefficient: Optional[float] = None,
    # Noise params
    noise: Optional[bool] = None,
    zeta0: Optional[float] = None,
    noise_profile: Optional[NoiseProfile] = None,
    decay_steps: Optional[int] = None,
    decay_stride: Optional[int] = None,
    reset_period: Optional[int] = None,
    noise_distribution: Optional[NoiseDistribution] = None,
    zeta_min: Optional[float] = None,
):
    """
    Override the values of the pre-set and fine-tuned quantum physical
    constants behind the Simulated Bifurcation algorithm.

    Parameters
    ----------
    time_step: float, optional
        Temporal discretization step.
    pressure_slope: float, optional
        Adiabatic system evolution rate.
    heat_coefficient: float, optional
        Influence of heating for HbSB or HdSB.

    Notes
    -----
    All parameters are keyword-only and optional with a default
    value to `None`. `None` means that the variable is not
    changed in the environment.

    To set a default dtype and a default device for tensors
    please use `torch.set_default_dtype` and `torch.set_default_device`.
    """
    if time_step is not None:
        ENVIRONMENT.set_time_step(time_step)
    if pressure_slope is not None:
        ENVIRONMENT.set_pressure_slope(pressure_slope)
    if heat_coefficient is not None:
        ENVIRONMENT.set_heat_coefficient(heat_coefficient)

    if self_coupling_coefficient is not None:
        ENVIRONMENT.set_self_coupling_coefficient(self_coupling_coefficient)
    if adjacency_coupling_coefficient is not None:
        ENVIRONMENT.set_adjacency_coupling_coefficient(adjacency_coupling_coefficient)

    if noise is not None:
        ENVIRONMENT.set_noise(noise)
    if zeta0 is not None:
        ENVIRONMENT.set_zeta0(zeta0)
    if noise_profile is not None:
        ENVIRONMENT.set_noise_profile(noise_profile)
    if decay_steps is not None:
        ENVIRONMENT.set_decay_steps(decay_steps)
    if decay_stride is not None:
        ENVIRONMENT.set_decay_stride(decay_stride)
    if reset_period is not None:
        ENVIRONMENT.set_reset_period(reset_period)
    if noise_distribution is not None:
        ENVIRONMENT.set_noise_distribution(noise_distribution)
    if zeta_min is not None:
        ENVIRONMENT.set_zeta_min(zeta_min)


def reset_env() -> None:
    """
    Reset the Simulated Bifurcation algorithm quantum physical
    constants to their original fine-tuned value:

    - time step: 0.1
    - pressure slope: 0.01
    - heat coefficient: 0.06
    """
    ENVIRONMENT.reset()
