import torch
import torch.nn as nn


class Swish_fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_tensors[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))


class Swish(nn.Module):
    def forward(self, input_tensor):
        return Swish_fn.apply(input_tensor)


class SinU(nn.Module):
    def forward(self, input_tensor):
        return torch.sin(input_tensor)


def resolve_norm(num_features, mode="batch"):
    """Helper function to return a Batch/Layer/NodeNorm layer"""
    if mode == "batch":
        return nn.BatchNorm1d(
            num_features,
            momentum=0.4,
            affine=True,
        )
    elif mode == "layer":
        return nn.LayerNorm(
            num_features,
            elementwise_affine=True,
        )
    elif mode == "node":
        return nn.LayerNorm(
            num_features,
            elementwise_affine=False,
        )
    elif mode == "none":
        return nn.Identity()
    else:
        raise NotImplementedError("Unsupported normalization layer")


def resolve_activation(activation_type):
    """Helper function to return an activation function"""

    if activation_type == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.05, inplace=True)
    elif activation_type == "Softplus":
        return nn.Softplus()
    elif activation_type == "swish":
        return Swish()
    elif activation_type == "sinu":
        return SinU()
    elif activation_type == "torch_swish":
        return nn.SiLU()
    else:
        raise NotImplementedError("Unsupported activation function")
