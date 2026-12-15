"""FlashSAC-style policy mean for the nominal DLO architecture experiment."""

import flax.linen as nn


class FlashSACMean(nn.Module):
    width: int
    action_size: int

    @nn.compact
    def __call__(self, inputs, *, training=False):
        def normalize(x, name):
            return nn.BatchNorm(
                use_running_average=not training, momentum=0.99, name=name
            )(x)

        def project(x, width, name):
            return nn.Dense(
                width,
                use_bias=False,
                kernel_init=nn.initializers.orthogonal(),
                name=name,
            )(x)

        hidden = project(normalize(inputs, "input_norm"), self.width, "embed")
        for index in range(2):
            expanded = project(hidden, 4 * self.width, f"expand_{index}")
            expanded = nn.relu(normalize(expanded, f"expand_norm_{index}"))
            residual = project(expanded, self.width, f"project_{index}")
            hidden = hidden + nn.relu(normalize(residual, f"project_norm_{index}"))
        hidden = nn.RMSNorm(name="output_norm")(hidden)
        return nn.Dense(self.action_size, name="mean")(hidden)
