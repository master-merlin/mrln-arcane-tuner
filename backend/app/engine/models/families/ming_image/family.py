"""Ming-Image model family registration."""

from app.engine.core.definitions import ModelFamily


class MingImageFamily(ModelFamily):
    """Ming-Image 0.2 Design implementation of the ModelFamily logic provider."""

    family_name = "ming_image"
    archetype = "latent_diffusion"

    def get_trainer_class(self):
        # Imported at call time: the trainer pulls in torch-heavy modules, and a family module must
        # never raise at import (ARCHITECTURE D1).
        from .trainer import MingImageTrainer

        return MingImageTrainer
