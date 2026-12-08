import math
from loguru import logger
from omegaconf import OmegaConf

try:
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.register_new_resolver("if", lambda pred, a, b: a if pred else b)
    OmegaConf.register_new_resolver("eq", lambda x, y: x.lower() == y.lower())
    OmegaConf.register_new_resolver("sqrt", lambda x: math.sqrt(float(x)))
    OmegaConf.register_new_resolver("sum", lambda x: sum(x))
    OmegaConf.register_new_resolver("ceil", lambda x: math.ceil(x))
    OmegaConf.register_new_resolver("int", lambda x: int(x))
    OmegaConf.register_new_resolver("len", lambda x: len(x))
    OmegaConf.register_new_resolver("sum_list", lambda lst: sum(lst))
except Exception as e:
    logger.warning(f"Warning: Some resolvers already registered: {e}")


def merge_training_and_runtime_config(train_config, override_config):
    """Merge deploy settings while preserving checkpoint policy control data."""
    eval_overrides = OmegaConf.select(train_config, "eval_overrides")
    if eval_overrides is not None:
        train_config = OmegaConf.merge(train_config, eval_overrides)

    config = OmegaConf.merge(train_config, override_config)
    gain_source = str(
        OmegaConf.select(config, "deploy.policy_control_gains_source", default="runtime")
    ).strip().lower()
    if gain_source == "checkpoint":
        # Training derives each action scale as 0.25 * effort_limit / kp, so
        # effort limits and gains must come from the same checkpoint config.
        checkpoint_effort_limits = OmegaConf.select(
            train_config, "robot.dof_effort_limit_list"
        )
        if checkpoint_effort_limits is None:
            raise ValueError(
                "Checkpoint config is missing robot.dof_effort_limit_list"
            )
        OmegaConf.update(
            config,
            "robot.dof_effort_limit_list",
            OmegaConf.to_container(checkpoint_effort_limits, resolve=True),
            merge=False,
        )
        for field_name in ("stiffness", "damping"):
            checkpoint_value = OmegaConf.select(train_config, f"robot.control.{field_name}")
            if checkpoint_value is None:
                raise ValueError(
                    f"Checkpoint config is missing robot.control.{field_name}"
                )
            OmegaConf.update(
                config,
                f"robot.control.{field_name}",
                OmegaConf.to_container(checkpoint_value, resolve=True),
                merge=False,
            )
    elif gain_source != "runtime":
        raise ValueError(
            "deploy.policy_control_gains_source must be 'checkpoint' or 'runtime', "
            f"got {gain_source!r}"
        )
    return config

# OmegaConf.register_new_resolver("eval", eval)
# OmegaConf.register_new_resolver("if", lambda pred, a, b: a if pred else b)
# OmegaConf.register_new_resolver("eq", lambda x, y: x.lower() == y.lower())
# OmegaConf.register_new_resolver("sqrt", lambda x: math.sqrt(float(x)))
# OmegaConf.register_new_resolver("sum", lambda x: sum(x))
# OmegaConf.register_new_resolver("ceil", lambda x: math.ceil(x))
# OmegaConf.register_new_resolver("int", lambda x: int(x))
# OmegaConf.register_new_resolver("len", lambda x: len(x))
# OmegaConf.register_new_resolver("sum_list", lambda lst: sum(lst))
