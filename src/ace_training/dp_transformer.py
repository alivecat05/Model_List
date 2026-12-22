"""Three-view image-conditioned diffusion transformer used in the L0 comparison."""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion


class ImageTransformer(nn.Module):
    def __init__(self, encoder, noise, config):
        super().__init__()
        self.obs_encoder = encoder
        self.normalizer = LinearNormalizer()
        self.scheduler = noise
        self.obs_steps = config["n_obs_steps"]
        self.model = TransformerForDiffusion(
            input_dim=16, output_dim=16, horizon=config["horizon"],
            n_obs_steps=self.obs_steps, cond_dim=encoder.output_shape()[0],
            n_layer=config["layers"], n_head=config["heads"], n_emb=config["width"],
            n_cond_layers=0, p_drop_emb=0.0, p_drop_attn=0.3, causal_attn=True,
            time_as_cond=True, obs_as_cond=True,
        )

    def set_normalizer(self, normalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def forward(self, batch):
        obs = self.normalizer.normalize(batch["obs"])
        clean = self.normalizer["action"].normalize(batch["action"])
        features = self.obs_encoder({k: v.flatten(0, 1) for k, v in obs.items()})
        cond = features.reshape(clean.shape[0], self.obs_steps, -1)
        noise = torch.randn_like(clean)
        t = torch.randint(self.scheduler.config.num_train_timesteps, (len(clean),), device=clean.device)
        noisy = self.scheduler.add_noise(clean, noise, t)
        pred = self.model(noisy, t, cond=cond)
        return F.mse_loss(pred.float(), noise.float())

    def optimizer(self, settings):
        groups = self.model.get_optim_groups(weight_decay=1e-3)
        groups.append(dict(params=self.obs_encoder.parameters(), weight_decay=settings["weight_decay"]))
        return torch.optim.AdamW(groups, lr=settings["lr"], betas=(0.9, 0.95))
