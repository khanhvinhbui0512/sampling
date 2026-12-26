"""LLaDA adapter shared by Base, ReMDM, TLC, and MDM-VGB."""

import math

import torch


class LLaDAHarness:
    prompted_denoising = True
    def __init__(self, model_name="GSAI-ML/LLaDA-8B-Instruct", device=None, dtype="bf16"):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype == "bf16" and self.device.type != "cuda":
            raise ValueError("bf16 LLaDA requires CUDA; choose dtype=fp32 on CPU")
        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, torch_dtype=torch_dtype
        ).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        self.mask_id = int(getattr(self.model.config, "mask_token_id", 126336))
        self.eos_id = self.tokenizer.eos_token_id
        self.stop_ids = {int(self.eos_id)} if self.eos_id is not None else set()
        eot_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if eot_id is not None and self.tokenizer.convert_ids_to_tokens(eot_id) == "<|im_end|>":
            self.stop_ids.add(int(eot_id))
        if self.tokenizer.pad_token_id == self.mask_id:
            raise ValueError("Tokenizer padding token cannot equal LLaDA mask token")
        self.vocab_size = int(self.model.config.vocab_size)
        self.model_rows = 0

    def decode_state(self, state):
        ids = [int(token) for token in state]
        if self.mask_id in ids:
            return ""
        for index, token in enumerate(ids):
            if token in self.stop_ids:
                ids = ids[:index]
                break
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def _prompts(self, prompts):
        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                tokenize=False,
            ) for prompt in prompts
        ]
        encoded = self.tokenizer(
            rendered, add_special_tokens=False, padding=True, return_tensors="pt"
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)

    @torch.no_grad()
    def denoise_logits(self, input_ids, time=None, prompts=None):
        del time  # LLaDA's public denoiser has no timestep argument.
        if prompts is None:
            raise ValueError("LLaDA requires a prompt for every generated state")
        states = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if states.ndim != 2 or len(prompts) != len(states):
            raise ValueError("Expected one equal-length state per prompt")
        prefix, attention = self._prompts(prompts)
        full = torch.cat([prefix, states], dim=1)
        attention = torch.cat([attention, torch.ones_like(states)], dim=1)
        logits = self.model(full, attention_mask=attention).logits[:, prefix.shape[1]:]
        self.model_rows += len(states)
        return logits.detach()

    @torch.no_grad()
    def logits_batch(self, prompts, states):
        scores = self.denoise_logits(states, prompts=prompts).float()
        scores[..., self.mask_id] = -math.inf
        return scores.log_softmax(-1)

    @torch.no_grad()
    def complete_from_state(self, prompt, state, steps, temperature=1.0):
        """Confidence-based completion used by Base and the VGB rollout verifier."""
        if int(steps) <= 0:
            raise ValueError("steps must be positive")
        state = torch.as_tensor(state, dtype=torch.long, device=self.device).clone().reshape(1, -1)
        masks = state.eq(self.mask_id)
        initial_count = int(masks.sum())
        calls = 0
        for step in range(min(int(steps), initial_count)):
            masks = state.eq(self.mask_id)
            if not masks.any():
                break
            logits = self.denoise_logits(state, prompts=[prompt]).float()
            calls += 1
            logits[..., self.mask_id] = -math.inf
            if temperature == 0:
                tokens = logits.argmax(-1)
            else:
                probs = torch.softmax(logits.double() / float(temperature), -1)
                tokens = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(state.shape)
            confidence = torch.softmax(logits.double(), -1).gather(-1, tokens[..., None]).squeeze(-1)
            remaining_steps = min(int(steps), initial_count) - step
            quota = max(1, math.ceil(int(masks.sum()) / remaining_steps))
            positions = confidence.masked_fill(~masks, -math.inf).topk(quota, dim=-1).indices
            state.scatter_(1, positions, tokens.gather(1, positions))
        return state[0].tolist(), calls

    def generate_batch_with_stats(self, prompts, max_new_tokens=128, steps=32, temperature=1.0):
        samples = []
        for prompt in prompts:
            state, calls = self.complete_from_state(
                prompt, [self.mask_id] * int(max_new_tokens), steps, temperature
            )
            samples.append({
                "output": self.decode_state(state), "state": state,
                "stats": {"nfe": calls, "forward": calls, "backward": 0,
                          "steps": calls, "budget_exhausted": self.mask_id in state},
            })
        return samples
