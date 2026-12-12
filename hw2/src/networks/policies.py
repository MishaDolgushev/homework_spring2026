import itertools
from torch import nn
from torch.nn import functional as F
import torch.distributions as D
from torch import optim

import numpy as np
import torch
from torch import distributions

from infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array)."""
        # TODO: implement get_action
        action = self(ptu.from_numpy(obs))[0].sample()

        return ptu.to_numpy(action)

    def forward(self, obs: torch.FloatTensor):
        """
        This function defines the forward pass of the network.  You can return anything you want, but you should be
        able to differentiate through it. For example, you can return a torch.FloatTensor. You can also return more
        flexible objects, such as a `torch.distributions.Distribution` object. It's up to you!
        """
        if self.discrete:
            # TODO: define the forward pass for a policy with a discrete action space.
            logits = self.logits_net(obs)
            # print("logits shape: ", logits.shape)
            cnt_distributions = 1 if logits.ndim == 1 else logits.shape[0]
            if cnt_distributions == 1:
                policy_dist = [
                    torch.distributions.categorical.Categorical(logits=logits)
                ]
            else:
                policy_dist = [
                    torch.distributions.categorical.Categorical(logits=logits[i])
                    for i in range(cnt_distributions)
                ]
        else:
            # TODO: define the forward pass for a policy with a continuous action space.
            means = self.mean_net(obs)
            cnt_distributions = 1 if means.ndim == 1 else means.shape[0]
            if cnt_distributions == 1:
                policy_dist = [
                    torch.distributions.multivariate_normal.MultivariateNormal(
                        means, torch.diag(self.logstd.exp().pow(2))
                    )
                ]
            else:
                policy_dist = [
                    torch.distributions.multivariate_normal.MultivariateNormal(
                        means[i], torch.diag(self.logstd.exp().pow(2))
                    )
                    for i in range(cnt_distributions)
                ]
        return policy_dist

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """
        Performs one iteration of gradient descent on the provided batch of data. You don't need to implement this
        method in the base class, but you do need to implement it in the subclass.
        """
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """Implements the policy gradient actor update."""
        self.optimizer.zero_grad()
        obs = ptu.from_numpy(obs)
        actions = ptu.from_numpy(actions)
        advantages = ptu.from_numpy(advantages)
        # TODO: compute the policy gradient actor loss
        policy_distributions = self(obs)
        actions_log_probs = torch.stack(
            [
                policy_distributions[i].log_prob(action)
                for i, action in enumerate(actions)
            ]
        )
        loss = -(actions_log_probs * advantages).mean()

        # TODO: perform an optimizer step
        loss.backward()
        self.optimizer.step()

        return {
            "Actor Loss": loss.item(),
        }
