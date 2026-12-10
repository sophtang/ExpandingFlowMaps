"""Train a flow-map student from the EMA of the paired LM1B teacher."""

import torch

from eflow.algo import EFlow, EFM


class PairedTeacherStudent(EFM):
    def _paired_teacher_compatibility_keys(self):
        return ("noise_scale", "mixing_schedule", "argmax_quadratic_eps", "insert_end",
                "insertion_schedule", "per_position_adaln")

    def _load_teacher_model(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config = checkpoint["hyper_parameters"]["config"]
        teacher = EFlow(config, tokenizer=self.tokenizer)
        if teacher.use_time_reparam != self.use_time_reparam:
            raise ValueError("The paired teacher and student must use the same time convention.")
        for key in self._paired_teacher_compatibility_keys():
            if config.algo[key] != self.config.algo[key]:
                raise ValueError(f"The paired teacher and student disagree on {key}.")

        params = [p for p in teacher._get_parameters() if p.requires_grad]
        averaged = checkpoint["ema"]["shadow_params"]
        if [p.shape for p in params] != [p.shape for p in averaged]:
            raise ValueError("The teacher EMA does not match the backbone and heads.")
        with torch.no_grad():
            for dst, src in zip(params, averaged, strict=True):
                dst.copy_(src)
        self._teacher_insertion_head_sd = teacher.insertion_head.state_dict()
        self._teacher_length_head_sd = teacher.length_head.state_dict()
        print("Loaded paired teacher EMA for the frozen denoiser and student heads.", flush=True)
        return teacher.backbone.eval().requires_grad_(False)

    def _initialize_student_from_teacher(self):
        super()._initialize_student_from_teacher()
        if self.ema is not None:
            with torch.no_grad():
                for shadow, param in zip(self.ema.shadow_params, self._get_parameters(), strict=True):
                    shadow.copy_(param)

    @torch.no_grad()
    def teacher_forward(self, x_t, tau, noise_levels):
        # use the paired teacher's local-clock conditioning for nonlinear mixing
        sigma = self._process_sigma(tau.unsqueeze(-1) if tau.ndim == 1 else tau)
        pp_time = self._local_from_sigma(noise_levels)
        self.teacher_model.eval()
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            logits = self.teacher_model(x_t, sigma, noise_levels, pp_time=pp_time)
        return self._process_model_output(logits)
