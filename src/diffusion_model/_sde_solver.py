# Copyright (c) 2025 Javad Komijani

"""
This module provides tools for integrating stochastic differential equations
(SDEs) using the Euler–Maruyama method. It includes a callable integrator
function (`integrate_sde`) and a PyTorch module (`SDEIntegrator`) for evolving
systems governed by SDEs within neural network pipelines.

Typical use cases include simulating noisy dynamical systems, modeling
stochastic processes, or embedding SDE integration into differentiable models.
"""

import functools
from typing import Callable, Tuple, Union

import torch


# =============================================================================
class SDEIntegrator(torch.nn.Module):
    """
    A PyTorch module that integrates a system governed by a stochastic
    differential equation (SDE) from an initial state over a time span.
    """
    def __init__(
        self,
        func: Callable,
        t_span: Tuple[float, float],
        **solver_kwargs
    ):
        """
        Initialize the SDEIntegrator.

        Parameters
        ----------
        func : callable
            The drift function f(t, y, *args) defining the deterministic
            part of the SDE.
        t_span : tuple of float
            A tuple (t0, t1) defining the integration interval.
        **solver_kwargs :
            Additional keyword arguments passed to the integrate_sde function,
            such as step_size, noise_scale, and method.
        """
        super().__init__()
        self.func = func
        self.t_span = t_span
        self.integrate_sde = functools.partial(integrate_sde, **solver_kwargs)

    def forward(self, y0: torch.Tensor, args: Tuple = None) -> torch.Tensor:
        """
        Integrates the SDE from initial to final time in t_span.

        Parameters
        ----------
        y0 : torch.Tensor
            Initial state variable at the start of integration.
        args : tuple, optional
            Additional arguments to pass to the drift function.

        Returns
        -------
        torch.Tensor
            Final state after integration.
        """
        return self.integrate_sde(self.func, self.t_span, y0, args=args)


# =============================================================================
def integrate_sde(
    func: Callable,
    t_span: Tuple[float, float],
    y0: torch.Tensor,
    noise_scale: float = 1.0,
    args: Union[Tuple, torch.Tensor] = None,
    step_size: float = 1e-3,
    num_steps: int = None,
    method: Union[str, Callable] = 'Euler-Maruyama'
) -> torch.Tensor:
    """
    Solve an initial value problem for a system of stochastic differential
    equations (SDEs).

    The system is defined as:
        dy/dt = f(t, y; p) + n(t)

    where `y` is the state, `f` is the deterministic drift, and `n` is noise.

    Parameters
    ----------
    func : callable
        Function computing the deterministic derivative f(t, y, *args).
    t_span : tuple of float
        Start and end times of integration, e.g. (t0, t1).
    y0 : torch.Tensor
        Initial value of the state variable y at t = t0.
    noise_scale : float, optional
        Scaling factor for the stochastic noise term (default: 1.0).
    args : tuple or torch.Tensor, optional
        Additional parameters passed to func (default: None).
    step_size : float, optional
        Approximate step size (default: 1e-3).
    num_steps : int, optional
        Overrides step_size if given.
    method : str or callable, optional
        Integration method ('Euler-Maruyama' or custom function).

    Returns
    -------
    torch.Tensor
        Final state after integration.
    """
    if callable(method):
        step_fn = method
    elif method == 'Euler-Maruyama':
        step_fn = euler_maruyama_step
    else:
        raise ValueError(f"Unsupported integration method: {method}")

    if args is None:
        args = ()
    elif not isinstance(args, tuple):
        args = (args,)

    if num_steps is None:
        num_steps = max(1, int(abs((t_span[1] - t_span[0]) / step_size)))

    time_grid = torch.linspace(
        t_span[0], t_span[1], num_steps + 1, device=y0.device
    )

    # (re)define step size
    step_size = time_grid[1] - time_grid[0]

    y = y0

    for t in time_grid[:-1]:
        y = step_fn(func, t, y, step_size, noise_scale, *args)

    return y


# =============================================================================
def euler_maruyama_step(
    func: Callable,
    t: float,
    y: torch.Tensor,
    dt: float,
    noise_scale: float,
    *args
) -> torch.Tensor:
    """
    Perform a single Euler–Maruyama integration step.

    Approximates the solution of a stochastic differential equation (SDE)
    over a small time increment dt.

    Parameters
    ----------
    func : callable
        Function computing the deterministic derivative f(t, y, *args).
    t : float
        Current time.
    y : torch.Tensor
        Current state variable.
    dt : float
        Time step for this update.
    noise_scale : float
        Coefficient scaling the stochastic term.
    *args :
        Additional arguments passed to func.

    Returns
    -------
    torch.Tensor
        Updated state after a single Euler–Maruyama step.
    """
    # Generate standard Gaussian noise with the same shape as var
    noise = torch.randn_like(y)

    # Deterministic and stochastic increments
    drift = func(t, y, *args) * dt
    diffusion = (abs(dt)**0.5 * noise_scale) * noise

    return y + drift + diffusion
