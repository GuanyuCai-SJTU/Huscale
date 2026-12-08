import torch
from torch import Tensor
from termcolor import colored
from loguru import logger



# @time_prot_cls_dec_
# TimePortion: 1.57%
class HistoryHandler:

    def __init__(self, num_envs, history_config, obs_dims, device):
        self.obs_dims = obs_dims
        self.device = device
        self.num_envs = num_envs
        self.history = {}

        self.buffer_config = {}
        for aux_key, aux_config in history_config.items():
            for obs_key, obs_num in aux_config.items():
                if obs_key in self.buffer_config:
                    self.buffer_config[obs_key] = max(self.buffer_config[obs_key], obs_num)
                else:
                    self.buffer_config[obs_key] = obs_num

        for key in self.buffer_config.keys():
            self.history[key] = torch.zeros(num_envs, self.buffer_config[key], obs_dims[key], device=self.device)

        logger.info(colored("History Handler Initialized", "green"))
        for key, value in self.buffer_config.items():
            logger.info(f"Key: {key}, Value: {value}")

    def reset(self, reset_ids):
        if len(reset_ids)==0:
            return
        for key in self.history.keys():
            # Multiplication preserves NaN/Inf; a reset must replace the values.
            self.history[key][reset_ids] = 0.

    def add(self, key: str, value: Tensor):
        history = self.history[key]
        history[:, 1:] = history[:, :-1].clone()
        history[:, 0].copy_(value)

    def query(self, key: str):
        return self.history[key]
