"""Simple fitted input-output models of spiking systems."""

from .glm import PoissonGLM, cross_prediction, raised_cosine_basis

__all__ = ["PoissonGLM", "cross_prediction", "raised_cosine_basis"]
