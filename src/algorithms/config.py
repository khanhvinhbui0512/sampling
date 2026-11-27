import math


DIFFUSION_BASELINES = {"ReMDM", "Two-Temperatures", "Temperature"}
VGR_ALGORITHMS = {"VGR", "VGR-SWR"}
VGB_ALGORITHMS = {"VGB", "VGB-Momentum", "VGB-Tree"}
VALUE_GUIDED_ALGORITHMS = {"BoN"} | VGR_ALGORITHMS | VGB_ALGORITHMS
ALGORITHMS = {"Base", "BoN-MMR", "CARS", "SMC", "Tree-Backtrack"} | VALUE_GUIDED_ALGORITHMS | DIFFUSION_BASELINES
ALGORITHM_CONFIG_KEYS = {"BoN", "BoN-MMR", "VGR-SWR", "CARS", "value_guidance", "SMC", "Tree-Backtrack", "VGB-Tree"} | DIFFUSION_BASELINES
CARS_CONFIG_KEYS = {
    "batch_size", "length", "max_steps", "max_steps_multiplier",
    "prune_terminal_tokens", "reward_threshold", "stop_on_eos", "temperature",
}
VALUE_GUIDANCE_SECTION_KEYS = {"backward", "momentum", "state_value", "terminal", "budget"}
VALUE_GUIDANCE_BASE_KEYS = {
    "L_f",
    "K",
    "filter_forward_tokens",
    "forward_selection",
    "length",
    "max_steps",
    "max_steps_multiplier",
    "stop_on_eos",
    "temperature",
}
VGR_CONFIG_KEYS = {
    "L_f",
    "K",
    "filter_forward_tokens",
    "forward_selection",
    "length",
    "temperature",
}
BACKWARD_CONFIG_KEYS = {"L_b", "B", "lambda", "backward_selection"}
MOMENTUM_CONFIG_KEYS = {"chi"}
STATE_VALUE_CONFIG_KEYS = {"gamma", "up_prob", "value_eps"}
TERMINAL_CONFIG_KEYS = {
    "accept_without_exact",
    "candidate_value",
    "force_complete",
    "keep_best",
    "reject",
    "value",
}
BUDGET_CONFIG_KEYS = {"unit"}
MISPLACED_ALGORITHM_ROOT_KEYS = (
    ALGORITHM_CONFIG_KEYS
    | VALUE_GUIDANCE_BASE_KEYS
    | BACKWARD_CONFIG_KEYS
    | MOMENTUM_CONFIG_KEYS
    | STATE_VALUE_CONFIG_KEYS
)
VALUE_GUIDANCE_SECTION_ALLOWED_KEYS = {
    "backward": BACKWARD_CONFIG_KEYS,
    "momentum": MOMENTUM_CONFIG_KEYS,
    "state_value": STATE_VALUE_CONFIG_KEYS,
    "terminal": TERMINAL_CONFIG_KEYS,
    "budget": BUDGET_CONFIG_KEYS,
}


def dict_section(config, key):
    value = config.get(key)
    return dict(value) if isinstance(value, dict) else {}


def _section(config, key):
    value = config.setdefault(key, {})
    if not isinstance(value, dict):
        raise TypeError(f"{key} must be a mapping")
    return value


def value_guidance_section(config):
    return _section(_section(config, "algorithms"), "value_guidance")


def apply_budget_overrides(config, algorithm, n=None, max_steps_multiplier=None):
    if n is not None:
        n = int(n)
        if n <= 0:
            raise ValueError("--N must be positive")
    if max_steps_multiplier is not None:
        max_steps_multiplier = int(max_steps_multiplier)
        if max_steps_multiplier <= 0:
            raise ValueError("--max-steps-multiplier must be positive")

    if algorithm in DIFFUSION_BASELINES:
        if max_steps_multiplier is not None:
            raise ValueError("Use --steps for diffusion baselines, not --max-steps-multiplier")
        if n is not None:
            _section(_section(config, "algorithms"), algorithm)["N"] = n
        return

    if algorithm == "BoN-MMR":
        if max_steps_multiplier is not None:
            raise ValueError("Use --steps for BoN-MMR, not --max-steps-multiplier")
        if n is not None:
            _section(_section(config, "algorithms"), algorithm)["N"] = n
        return

    if algorithm == "BoN":
        if max_steps_multiplier is not None:
            raise ValueError("--max-steps-multiplier is only supported for CARS, VGB, and VGB-Momentum")
        if n is not None:
            _section(_section(config, "algorithms"), "BoN")["N"] = n
        return

    if algorithm == "CARS":
        if n is not None and max_steps_multiplier is not None and n != max_steps_multiplier:
            raise ValueError("--N and --max-steps-multiplier must match when both are provided")
        multiplier = n if n is not None else max_steps_multiplier
        if multiplier is not None:
            _section(_section(config, "algorithms"), "CARS")["max_steps_multiplier"] = multiplier
        return

    if algorithm == "Tree-Backtrack":
        if n is not None:
            raise ValueError("Tree-Backtrack uses --max-steps-multiplier for its move budget")
        if max_steps_multiplier is not None:
            _section(_section(config, "algorithms"), algorithm)["max_steps_multiplier"] = max_steps_multiplier
        return

    if algorithm in VGB_ALGORITHMS:
        if n is not None and max_steps_multiplier is not None and n != max_steps_multiplier:
            raise ValueError("--N and --max-steps-multiplier must match when both are provided")
        multiplier = n if n is not None else max_steps_multiplier
        if multiplier is not None:
            value_guidance_section(config)["max_steps_multiplier"] = multiplier
        return

    if n is not None:
        raise ValueError("--N is only supported for BoN, CARS, VGB, and VGB-Momentum")
    if max_steps_multiplier is not None:
        raise ValueError("--max-steps-multiplier is only supported for CARS, VGB, and VGB-Momentum")


def algorithm_slug(algorithm):
    return str(algorithm).lower().replace("-", "_")


def tree_backtrack_config(config):
    cfg = {
        "temperature": dict_section(config, "generation").get("temperature", 1.0),
        "shortlist": 4, "max_steps_multiplier": 3, "backtrack_window": 4,
        "max_backtracks": 2, "drop_ratio": 0.5,
        "cache": True, "exclusion": True, "backtracking": False,
        "reveal_policy": "prefix", "backtrack_trigger": "terminal",
        "budget": None, "frontier_batch_size": 32, "frontier_temperature": 0.25,
    }
    section = _algorithms_config(config).get("Tree-Backtrack", {})
    if not isinstance(section, dict):
        raise TypeError("algorithms.Tree-Backtrack must be a mapping")
    unknown = set(section) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown algorithms.Tree-Backtrack keys: {sorted(unknown)}")
    cfg.update(section)
    if cfg["reveal_policy"] not in ("prefix", "confidence"):
        raise ValueError("Tree-Backtrack.reveal_policy must be prefix or confidence")
    if cfg["backtrack_trigger"] not in ("terminal", "drawdown"):
        raise ValueError("Tree-Backtrack.backtrack_trigger must be terminal or drawdown")
    for key in ("shortlist", "max_steps_multiplier", "backtrack_window", "max_backtracks", "frontier_batch_size"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Tree-Backtrack.{key} must be a positive integer")
    for key in ("cache", "exclusion", "backtracking"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"Tree-Backtrack.{key} must be boolean")
    for key in ("temperature", "drop_ratio", "frontier_temperature"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Tree-Backtrack.{key} must be finite and positive")
    if cfg["drop_ratio"] > 1:
        raise ValueError("Tree-Backtrack.drop_ratio must be at most one")
    if cfg["budget"] is not None:
        if type(cfg["budget"]) is not int or cfg["budget"] < 1:
            raise ValueError("Tree-Backtrack.budget must be a positive integer or null")
        if cfg["reveal_policy"] != "prefix" or cfg["backtracking"] or not (cfg["cache"] and cfg["exclusion"]):
            raise ValueError("Budgeted Tree requires prefix reveal, cache, exclusion and forward-only search")
    return cfg


def smc_config(config):
    generation = dict_section(config, "generation")
    common = {"steps": generation.get("steps", 32),
              "batch_size": generation.get("batch_size", 256), "num_particles": 8,
              "ess_threshold": 0.5, "resampling": "systematic", "value_floor": 1e-6,
              "temperature": generation.get("temperature", 1.0), "terminal_resample": False,
              "output_mode": "population"}
    section = _algorithms_config(config).get("SMC", {})
    if not isinstance(section, dict):
        raise TypeError("algorithms.SMC must be a mapping")
    unknown = set(section) - set(common)
    if unknown:
        raise ValueError(f"Unknown algorithms.SMC keys: {sorted(unknown)}")
    common.update(section)
    for key in ("steps", "batch_size", "num_particles"):
        value = common[key]
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError(f"SMC.{key} must be a positive integer")
        common[key] = int(value)
    if common["batch_size"] < common["num_particles"]:
        raise ValueError("SMC.batch_size must cover one complete population")
    for key in ("temperature", "value_floor", "ess_threshold"):
        common[key] = float(common[key])
        if not math.isfinite(common[key]):
            raise ValueError(f"SMC.{key} must be finite")
    if common["temperature"] < 0 or common["value_floor"] <= 0:
        raise ValueError("SMC needs nonnegative temperature and positive value_floor")
    if not 0 <= common["ess_threshold"] <= 1:
        raise ValueError("SMC.ess_threshold must be in [0, 1]")
    if common["resampling"] not in {"systematic", "multinomial"}:
        raise ValueError("SMC.resampling must be systematic or multinomial")
    if not isinstance(common["terminal_resample"], bool):
        raise ValueError("SMC.terminal_resample must be boolean")
    if common["output_mode"] not in ("population", "weighted_one"):
        raise ValueError("SMC.output_mode must be population or weighted_one")
    return common


def diffusion_baseline_config(config, algorithm):
    if algorithm not in DIFFUSION_BASELINES:
        raise ValueError(f"Unknown diffusion baseline: {algorithm}")
    generation = dict_section(config, "generation")
    common = {"steps": generation.get("steps", 32),
              "batch_size": generation.get("batch_size", 256), "N": 1}
    if algorithm == "Temperature":
        common.update(temperature=generation.get("temperature", 1.0))
    elif algorithm == "ReMDM":
        common.update(temperature=generation.get("temperature", 1.0), eta=0.1,
                      schedule="rescale", switch_time=1.0, confidence=False)
    else:
        common.update(token_temperature=generation.get("temperature", 1.0),
                      position_temperature=1.0, mode="tlc", threshold=0.6)
    section = _algorithms_config(config).get(algorithm, {})
    if not isinstance(section, dict):
        raise TypeError(f"algorithms.{algorithm} must be a mapping")
    unknown = set(section) - set(common)
    if unknown:
        raise ValueError(f"Unknown algorithms.{algorithm} keys: {sorted(unknown)}")
    common.update(section)
    for key in ("steps", "batch_size", "N"):
        value = common[key]
        if isinstance(value, bool) or int(value) != value or int(value) <= 0:
            raise ValueError(f"{algorithm}.{key} must be a positive integer")
        common[key] = int(value)
    for key in ("temperature", "token_temperature", "position_temperature"):
        if key in common:
            value = float(common[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{algorithm}.{key} must be finite and nonnegative")
            common[key] = value
    if algorithm == "ReMDM":
        if common["schedule"] not in {"rescale", "cap"}:
            raise ValueError("ReMDM.schedule must be rescale or cap")
        for key in ("eta", "switch_time"):
            common[key] = float(common[key])
            if not 0 <= common[key] <= 1:
                raise ValueError(f"ReMDM.{key} must be in [0, 1]")
        if not isinstance(common["confidence"], bool):
            raise ValueError("ReMDM.confidence must be boolean")
    elif algorithm == "Two-Temperatures":
        common["mode"] = str(common["mode"]).lower()
        if common["mode"] not in {"tlc", "tct"}:
            raise ValueError("Two-Temperatures.mode must be tlc or tct")
        common["threshold"] = float(common["threshold"])
        if not 0 <= common["threshold"] <= 1:
            raise ValueError("Two-Temperatures.threshold must be in [0, 1]")
    return common


def bon_mmr_config(config):
    algorithms = _algorithms_config(config)
    generation = dict_section(config, "generation")
    common = {"steps": generation.get("steps", 32),
              "batch_size": generation.get("batch_size", 256),
              "temperature": generation.get("temperature", 1.0),
              "N": dict_section(algorithms, "BoN").get("N", 16),
              "mmr_lambda": 0.5, "archive_size": 2048,
              "fingerprint_radius": 2, "fingerprint_bits": 2048}
    section = algorithms.get("BoN-MMR", {})
    if not isinstance(section, dict):
        raise TypeError("algorithms.BoN-MMR must be a mapping")
    unknown = set(section) - set(common)
    if unknown:
        raise ValueError(f"Unknown algorithms.BoN-MMR keys: {sorted(unknown)}")
    common.update(section)
    for key in ("steps", "batch_size", "N", "archive_size", "fingerprint_radius", "fingerprint_bits"):
        value = common[key]
        minimum = 0 if key in {"archive_size", "fingerprint_radius"} else 1
        if isinstance(value, bool) or int(value) != value or value < minimum:
            raise ValueError(f"BoN-MMR.{key} must be an integer >= {minimum}")
        common[key] = int(value)
    common["temperature"] = float(common["temperature"])
    if not math.isfinite(common["temperature"]) or common["temperature"] < 0:
        raise ValueError("BoN-MMR.temperature must be finite and nonnegative")
    common["mmr_lambda"] = float(common["mmr_lambda"])
    if not 0 <= common["mmr_lambda"] <= 1:
        raise ValueError("BoN-MMR.mmr_lambda must be in [0, 1]")
    return common


def _algorithms_config(config):
    misplaced = sorted(key for key in MISPLACED_ALGORITHM_ROOT_KEYS if key in config)
    if misplaced:
        raise ValueError(f"algorithm config keys must live under algorithms: {misplaced}")
    algorithms = dict_section(config, "algorithms")
    unknown = sorted(key for key in algorithms if key not in ALGORITHM_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown algorithms sections: {unknown}")
    return algorithms


def _value_guidance_root(config):
    return dict_section(_algorithms_config(config), "value_guidance")


def cars_config(config):
    algorithms = _algorithms_config(config)
    section = algorithms.get("CARS", {})
    if not isinstance(section, dict):
        raise TypeError("algorithms.CARS must be a mapping")
    extra = sorted(set(section) - CARS_CONFIG_KEYS)
    if extra:
        raise ValueError(f"unknown algorithms.CARS keys: {extra}")
    generation = dict_section(config, "generation")
    cfg = {"batch_size": generation.get("batch_size", 64),
           "temperature": generation.get("temperature", 1.0),
           "max_steps_multiplier": 16, "reward_threshold": 1.0,
           "stop_on_eos": False, "prune_terminal_tokens": True}
    cfg.update(section)
    return cfg


def _value_guidance_base(config):
    root = _value_guidance_root(config)
    misplaced = sorted((BACKWARD_CONFIG_KEYS | MOMENTUM_CONFIG_KEYS | STATE_VALUE_CONFIG_KEYS) & set(root))
    if misplaced:
        raise ValueError(f"move algorithms.value_guidance keys into their section: {misplaced}")
    unknown = sorted(key for key in root if key not in VALUE_GUIDANCE_BASE_KEYS and key not in VALUE_GUIDANCE_SECTION_KEYS)
    if unknown:
        raise ValueError(f"unknown algorithms.value_guidance keys: {unknown}")
    for name, allowed in VALUE_GUIDANCE_SECTION_ALLOWED_KEYS.items():
        section = dict_section(root, name)
        extra = sorted(key for key in section if key not in allowed)
        if extra:
            raise ValueError(f"algorithms.value_guidance.{name} only supports {sorted(allowed)}; got {extra}")
    return {key: value for key, value in root.items() if key not in VALUE_GUIDANCE_SECTION_KEYS}


def _validate_bon_config(cfg):
    extra = sorted(key for key in cfg if key != "N")
    if extra:
        raise ValueError(f"algorithms.BoN only supports N; got {extra}")


def _merge_section(cfg, root, name):
    section = dict_section(root, name)
    cfg.update(section)


def _normalize_terminal_policy(cfg):
    terminal = cfg.pop("terminal", None)
    if terminal is None:
        return
    if not isinstance(terminal, dict):
        raise TypeError("algorithms.value_guidance.terminal must be a mapping")

    value = terminal.get("value")
    if value is not None:
        value = str(value)
        if value not in {"exact", "learned"}:
            raise ValueError(f"unknown terminal.value: {value}")
        cfg["terminal_value"] = value

    candidate_value = terminal.get("candidate_value")
    if candidate_value is not None:
        candidate_value = str(candidate_value)
        if candidate_value not in {"exact", "learned"}:
            raise ValueError(f"unknown terminal.candidate_value: {candidate_value}")
        cfg["terminal_candidate_value"] = candidate_value

    if "accept_without_exact" in terminal:
        cfg["terminal_accept_without_exact"] = bool(terminal["accept_without_exact"])
    if "force_complete" in terminal:
        cfg["terminal_force_complete"] = bool(terminal["force_complete"])
    if "reject" in terminal:
        cfg["terminal_reject"] = str(terminal["reject"])
    if "keep_best" in terminal:
        cfg["terminal_keep_best"] = bool(terminal["keep_best"])


def _normalize_budget_policy(cfg):
    budget = cfg.pop("budget", None)
    if budget is None:
        return
    if not isinstance(budget, dict):
        raise TypeError("algorithms.value_guidance.budget must be a mapping")
    unit = budget.get("unit")
    if unit is None:
        return
    unit = str(unit)
    if unit == "editable_tokens":
        cfg["budget_unit"] = "editable_tokens"
    elif unit == "length":
        cfg["budget_unit"] = "length"
    else:
        raise ValueError(f"unknown algorithms.value_guidance budget unit: {unit}")


def _strip_vgr_unused_config(cfg):
    for key in tuple(cfg):
        if key not in VGR_CONFIG_KEYS:
            cfg.pop(key, None)


def value_guidance_config(config, algorithm):
    if algorithm not in VALUE_GUIDED_ALGORITHMS:
        raise ValueError(f"unknown value-guided algorithm: {algorithm}")
    if algorithm == "BoN":
        cfg = dict_section(_algorithms_config(config), "BoN")
        _validate_bon_config(cfg)
        cfg["algorithm"] = algorithm
        cfg.setdefault("N", 1)
        return cfg

    cfg = _value_guidance_base(config)
    root = _value_guidance_root(config)
    for section_name in ("terminal", "budget"):
        section = dict_section(root, section_name)
        if section:
            cfg[section_name] = section
    if algorithm not in VGR_ALGORITHMS:
        _merge_section(cfg, root, "backward")
    if algorithm in {"VGB-Momentum", "VGB-Tree"}:
        _merge_section(cfg, root, "momentum")
    if algorithm not in VGR_ALGORITHMS:
        _merge_section(cfg, root, "state_value")
    _normalize_terminal_policy(cfg)
    _normalize_budget_policy(cfg)
    if algorithm in VGR_ALGORITHMS:
        _strip_vgr_unused_config(cfg)
    if algorithm == "VGR-SWR":
        section = _algorithms_config(config).get(algorithm, {})
        if not isinstance(section, dict):
            raise TypeError("algorithms.VGR-SWR must be a mapping")
        if set(section) - VGR_CONFIG_KEYS:
            raise ValueError("VGR-SWR only supports the VGR candidate settings")
        cfg.update(section)
        cfg["candidate_sampling"] = "gumbel_top_k"
        temperature = float(cfg.get("temperature", 1.0))
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("VGR-SWR.temperature must be finite and nonnegative")
        cfg["temperature"] = temperature
        if str(cfg.get("K", 8)).lower() != "all":
            k = cfg.get("K", 8)
            if isinstance(k, bool) or int(k) != k or int(k) <= 0:
                raise ValueError("VGR-SWR.K must be positive or all")
        if int(cfg.get("L_f", 8)) <= 0:
            raise ValueError("VGR-SWR.L_f must be positive")
    cfg["algorithm"] = algorithm
    cfg.setdefault("L_f", 8)
    cfg.setdefault("K", 8)
    if algorithm not in VGR_ALGORITHMS:
        cfg.setdefault("L_b", 8)
        cfg.setdefault("B", 1)
    if algorithm in {"VGB-Momentum", "VGB-Tree"}:
        cfg.setdefault("chi", None)
    if algorithm == "VGB-Tree":
        options = {"memory": True, "novelty": True, "exclusion": True}
        section = _algorithms_config(config).get(algorithm, {})
        if not isinstance(section, dict) or set(section) - options.keys():
            raise ValueError("algorithms.VGB-Tree supports memory, novelty and exclusion")
        options.update(section)
        if not all(isinstance(v, bool) for v in options.values()):
            raise ValueError("VGB-Tree switches must be boolean")
        options["novelty"] = options["memory"] and options["novelty"]
        cfg.update(options)
    return cfg
