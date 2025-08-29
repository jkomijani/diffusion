# Created by Javad Komijani, 2024

"""Implements the diffusion process."""

import torch
import scipy
import numpy as np

from lattice_ml.integrate import ODEFlow
from lattice_ml.integrate import ODEFlow_
from lattice_ml.integrate import AdjODEFlow_

from ._sdeint import integrate_sde
from ._sdeint import SDEIntegrator
from ._denoising_sdeflow import DenoisingSDEFlow

Tensor = torch.Tensor


# =============================================================================
class DiffusionProcess:
    r"""
    Implements a diffusion process as described by the following differential
    equation:

    .. math::
        \frac{d x(t)}{dt} = - \gamma x(t) + \sqrt{2} \sigma \eta(t)

    where :math:`\sigma = \sqrt{\gamma}`, and :math:`\gamma` is a user-defined
    constant.

    This class models a diffusion process that describes the evolution of a
    state variable :math:`x(t)` over time, influenced by a deterministic drift
    term (:math:`-\gamma x(t)`) and a stochastic term (:math:`\sigma \eta(t)`).
    Here, :math:`\eta_t` is a white Gaussian noise with zero mean and unit
    variance.

    The class also provides methods to simulate both the forward diffusion
    process and the reverse denoising process, as well as interfaces for
    working with deterministic flows.
    """

    def __init__(self, score_fn: torch.nn.Module, gamma: float = np.pi):
        """
        Initializes the diffusion process with a score function and an optional
        gamma value.

        Parameters
        ----------
        score_fn : torch.nn.Module
            A neural network or model that provides the score function
            (gradient of log-probability) of the diffusion process. The score
            function is used in the denoising process to guide the reverse flow
            of the system.

        gamma : float, optional
            The parameter controlling the strength of the drift term in the
            diffusion process. Default is np.pi.
        """
        self.score_fn = score_fn
        self.gamma = gamma
        self.sigma = gamma ** 0.5  # hard-wired constant based on gamma

    def build_denoising_drift(self, sigma_tilde: float):
        """
        Builds and returns the denoising drift function using DenoisingDrift
        class, which is a subclass of torch.nn.Module.
        This enables access to the score function's parameters automatically
        whenever needed for optimization.
        """
        return DenoisingDrift(self.score_fn, self.gamma, sigma_tilde)

    def run_for_training(self, x_0: Tensor, t_steps: Tensor, step_size: float):
        """
        Simulates the diffusion process for training purposes using the
        specified number of time steps. The process evolves from the initial
        state `x_0` through the time steps defined by `t_steps`.

        This method is typically used in training generative models by
        simulating the forward diffusion process.

        Parameters
        ----------
        x_0 : Tensor
            The initial state of the system at time 0.

        t_steps : Tensor
            A 1-dimensional tensor containing the number of time steps for
            the diffusion process. Its length must match the batch size of
            `x_0`.

        step_size : float
            The step size for discretizing the continuous-time process.
            Defines the size of each time increment in the simulation.

        Returns
        -------
        Tensor, Tensor, Tensor
            A tuple containing:
            - `x_t`: the final diffused states of the system,
            - `eps`: the noise samples used in the diffusion process,
            - `std`: the (exact) standard deviation of the noise samples.
        """
        # Expand t_steps dimensions to match x_0
        t_steps = t_steps.view(-1, *[1] * (x_0.ndim - 1))
        t_eval = step_size * t_steps

        # Compute decay and standard deviation factors
        dcy = torch.exp(-self.gamma * t_eval)  # decay factor of signal
        std = torch.sqrt(1 - dcy**2)  # std of integrated noise at time t_eval
        eps = torch.randn_like(x_0)  # normalized noise

        # Simulate the diffusion process
        x_t = dcy * x_0 + std * eps

        return x_t, eps, std

    def forward(self, x_0: Tensor, t_0: float = 0, t_eval: tuple = (1,)):
        """
        Simulates the diffusion process over a series of time steps.

        This method simulates the forward diffusion process, evolving the state
        `x_0` over the time points specified by `t_eval`.

        Parameters
        ----------
        x_0 : Tensor
            The initial state of the system at time `t_0`.

        t_0 : float, optional
            The initial time for the simulation. Default is 0.

        t_eval : tuple of float
            A sequence of times at which the state `x_t` of the system is
            evaluated. The times must be monotonically increasing.

        Returns
        -------
        list of Tensor
            A list containing the states `x_t` of the system at each time
            defined in `t_eval`.
        """
        x_eval = [None] * len(t_eval)

        for ind, t in enumerate(t_eval):
            assert t >= t_0, "`t_eval` must monotonically increase."

            # Compute decay and standard deviation factors for each time step
            dcy = np.exp(-self.gamma * (t - t_0))  # decay factor of the signal
            std = np.sqrt(1 - dcy**2)  # std of integrated noise at time t
            eps = torch.randn_like(x_0)  # generate normalized noise

            # Simulate the diffusion process
            x_eval[ind] = dcy * x_0 + std * eps

            # Update the state for the next round
            x_0, t_0 = x_eval[ind], t

        return x_eval

    def reverse(
        self,
        x_0: Tensor,
        t_0: float = 1,
        t_eval: tuple = (0,),
        method: str = 'Euler-Maruyama',
        step_size: float = 0.001,
        sigma_tilde: float = np.pi ** 0.5
    ):
        """
        Simulates the denoising process (reverse diffusion process) by applying
        the learned score function to gradually remove the noise and recover
        the clean signal.

        Parameters
        ----------
        x_0 : Tensor
            The state of the system at time `t_0`.

        t_0 : float, optional
            The initial time for the denoising process. Default is 1.

        t_eval : tuple of float
            A sequence of times at which the denoised state `x_t` of the system
            is evaluated. Times must be monotonically decreasing.

        method : str, optional
            The method for solving the SDE. Default is 'Euler-Maruyama'.

        step_size : float, optional
            The step size for discretizing the SDE. Default is 0.001.

        sigma_tilde : float, optional
            Coefficient of the noise term in the SDE (up to squared root of 2).
            Defaults to `sqrt(pi)`.

        Returns
        -------
        Tensor
            The denoised state at each time step.
        """
        # Put all key-word args in a dictionary to pass to the solver
        solver_kwargs = {
            'method': method,
            'step_size': step_size,
            'noise_scale': sigma_tilde
        }

        # Build the drift function used in the SDE
        drift = self.build_denoising_drift(sigma_tilde)

        x_eval = [None] * len(t_eval)

        for ind, t in enumerate(t_eval):
            assert t <= t_0, "`t_eval` must monotonically decrease."

            # Simulate the denoising process
            x_eval[ind] = integrate_sde(drift, (t_0, t), x_0, **solver_kwargs)

            # Update the state for the next round
            x_0, t_0 = x_eval[ind], t

        return x_eval

    def build_denoising_sde_integrator(
        self,
        t_span: tuple = (1, 0),
        method: str = 'predictor-corrector',
        step_size: float = 0.001,
        sigma_tilde: float = np.pi ** 0.5,
        langevin_step_size: float = 0.001,
        **solver_kwargs
    ):
        """
        Builds and returns an instance of `SDEIntegrator` that performs
        denoising using a stochastic ordinary differential equation (SDE).

        Parameters
        ----------
        t_span : tuple of float
            The time span for the denoising flow, usually from a higher time
            (e.g., 1) to a lower time (e.g., 0).

        method : str, optional
            The method for solving the SDE. Default is 'predictor-corrector'.

        step_size : float, optional
            The step size for discretizing the SDE. Default is 0.001.

        langevin_step_size: float, optional
            Step size for Langevin correction in 'predictor-corrector' method.
            Default is 0.001. Note that `langevin_step_size` is equivalent to
            `step_size * sigma_tilde ** 2`.

        sigma_tilde : float, optional
            Coefficient of the noise term in the SDE (up to squared root of 2).
            Defaults to `sqrt(pi)`. Relavant only for Euler-Maruyam method.

        **solver_kwargs:
            Additional keyword arguments relavant only for predictor-corrector
            method.

        Returns
        -------
        SDEIntegrator | DenoisingSDEFlow
            An instance of either of these classes depending on `method`.
        """
        if method == 'predictor-corrector':
            # Put all key-word args in a dictionary to pass to the solver
            solver_kwargs.update({
                'step_size': step_size,
                'langevin_step_size': langevin_step_size
            })

            # Build the drift function used in the predictor, an ODE
            # (sigma_tilde=0 for deterministic behavior of the predictor)
            drift_fn = self.build_denoising_drift(sigma_tilde=0)

            # Instantiate & return DenoisingSDEFlow
            return DenoisingSDEFlow(
                    drift_fn, self.score_fn, t_span, **solver_kwargs
                    )

        elif method == 'Euler-Maruyama':
            # Put all key-word args in a dictionary to pass to the solver

            solver_kwargs = {
                'method': method,
                'step_size': step_size,
                'noise_scale': np.sqrt(2) * sigma_tilde
            }

            # Build the drift function used in the SDE
            drift_fn = self.build_denoising_drift(sigma_tilde)

            # Instantiate & return SDEIntegrator
            return SDEIntegrator(drift_fn, t_span, **solver_kwargs)

        else:
            raise ValueError(f"Unsupported integration method: {method}")

    def build_denoising_odeflow(
        self,
        t_span: tuple = (1, 0),
        method: str = 'RK4',
        step_size: float = 0.001
    ):
        """
        Builds and returns an instance of `ODEFlow` that performs denoising
        using a deterministic ordinary differential equation (ODE).

        Unlike the denoising process, which solves a stochastic differential
        equation (SDE) for denoising, this method follows a deterministic
        approach.

        Parameters
        ----------
        t_span : tuple of float
            The time span for the denoising flow, usually from a higher time
            (e.g., 1) to a lower time (e.g., 0).

        method : str, optional
            The method to be used for solving the ODE. Default is 'RK4'.

        step_size : float, optional
            The step size for discretizing the ODE. Default is 0.001.

        Returns
        -------
        ODEFlow
            An instance of the `ODEFlow` class that can be used to perform
            denoising using the deterministic ODE method.
        """
        # Build the drift function used in the ODE
        # (sigma_tilde=0 for deterministic behavior)
        drift_fn = self.build_denoising_drift(sigma_tilde=0)

        # Instantiate & return the ODE flow with drift_fn & solver parameters
        return ODEFlow(drift_fn, t_span, method=method, step_size=step_size)

    def build_denoising_odeflow_(
        self,
        t_span: tuple = (1, 0),
        method: str = 'RK4',
        step_size: float = 0.001,
        num_hutchinson_samples: int = 1,
        adjoint_backprop: bool = True
    ):
        """
        Builds and returns an instance of `ODEFlow_` or `AdjODEFlow_` that
        performs denoising using a deterministic ordinary differential equation
        (ODE) and also returns the log-Jacobian of the flow.

        Unlike the denoising process, which solves a stochastic differential
        equation (SDE) for denoising, this method follows a deterministic
        approach.

        This method is used to compute the log Jacobian of the flow along with
        the denoised state, which is useful for tasks like likelihood
        estimation and gradient-based optimization.

        Parameters
        ----------
        t_span : tuple of float
            The time span for the denoising flow, usually from a higher time
            (e.g., 1) to a lower time (e.g., 0).

        method : str, optional
            The method to be used for solving the ODE. Default is 'RK4'.

        step_size : float, optional
            The step size for discretizing the ODE. Default is 0.001.

        num_hutchinson_samples : int, optional
            The number of samples for Hutchinson estimator of the log-Jacobian
            of the flow. Default is 1.

        adjoint_backprop : bool, optional
            If True, the adjoint method is used for backpropagation, otherwise
            the standard method is used.

        Returns
        -------
        ODEFlow_ or AdjODEFlow_
            An instance of either the `ODEFlow_` or `AdjODEFlow_` class,
            depending on the choice of backpropagation method.
        """
        # Put all key-word arguments in a dictionary to pass to the solver
        solver_kwargs = {
            'method': method,
            'step_size': step_size,
            'num_hutchinson_samples': num_hutchinson_samples  # for Jacobian
        }

        # Build the drift function used in the ODE
        # (sigma_tilde=0 for deterministic behavior)
        drift_fn = self.build_denoising_drift(sigma_tilde=0)

        # Choose the appropriate ODE flow class: adjoint or standard
        flow_class_ = AdjODEFlow_ if adjoint_backprop else ODEFlow_

        # Instantiate & return the ODE flow with drift_fn & solver parameters
        return flow_class_(drift_fn, t_span, **solver_kwargs)


# =============================================================================
class DenoisingDrift(torch.nn.Module):
    """
    A subclass of `torch.nn.Module` that computes the drift term in the reverse
    diffusion process, also known as the denoising process.

    This class is used to compute the drift term at each step in the reverse
    diffusion process as part of the score-based generative modeling approach,
    typically for denoising tasks.
    """

    def __init__(self, score_fn, gamma: float, sigma_tilde: float):
        """
        Initializes the denoising drift module with the provided score function
        and gamma value.

        Parameters
        ----------
        score_fn : torch.nn.Module
            The score function (neural network) of the process.

        gamma : float
            The parameter controlling the strength of the drift term.

        sigma_tilde : float, optional
            A scaling factor for the stochastic term in the denoising process.
        """
        super().__init__()
        self.score_fn = score_fn
        self.gamma = gamma
        self.sigma = gamma ** 0.5  # hard-wired constant based on gamma
        self.sigma_tilde = sigma_tilde
        self.score_coeff = self.sigma ** 2 + sigma_tilde ** 2

    def forward(self, t: Tensor, x_t: Tensor):
        r"""
        Computes the drift term in the denoising process (reverse diffusion
        process).

        The drift term is computed as:

        .. math::
            \text{drift} =
                  -\gamma x(t)
                  - \frac{\sigma^2 + \tilde \sigma^2}{2}) \text{score}(t, x(t))

        where `score(t, x(t))` is the score function evaluated at time `t` and
        state `x_t`.

        Parameters
        ----------
        t : Tensor
            A 1-dimensional tensor representing time, corresponding to the
            batch axis of `x_t`.

        x_t : Tensor
            The state of the system at time `t`. This is the input to the score
            function and the variable being diffused.

        Returns
        -------
        Tensor
            The computed drift term for the reverse diffusion process, which is
            used in guiding the generative process in score-based models.
        """
        score = self.score_fn(t, x_t)  # Score (gradient of log-probability)

        # Return the drift term
        return -self.gamma * x_t - self.score_coeff * score


# =============================================================================
@torch.no_grad
def scipy_solve_ivp(func, t_span, x_0, t_eval=(0,), **solver_kwargs):
    """Solving an initial value problem with scipy."""
    x_shape = x_0.shape
    x_0 = x_0.cpu().numpy().ravel()

    def func_scipy_wrapper(t, x):
        t = torch.tensor([t]).repeat(x_shape[0])
        x = torch.tensor(x.reshape(x_shape))
        return func(t, x).cpu().numpy().ravel()

    res = scipy.integrate.solve_ivp(
        func_scipy_wrapper, t_span, x_0, t_eval=t_eval, **solver_kwargs
    )

    y_reshape = x_shape if len(t_eval) == 1 else (*x_shape, len(t_eval))

    return torch.tensor(res.y).reshape(*y_reshape)
