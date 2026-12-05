"""Model-picker entries for a single resident Flash-Next engine."""
from pathlib import Path


class LoopModes:
    def __init__(self, models, model_name, engine):
        if not isinstance(models, dict) or not models:
            raise ValueError("loop_pass_models must map alternative model IDs to pass counts")
        self.default_name = model_name.casefold()
        self.models = {}
        self.thinking = {}
        for name, options in models.items():
            if not isinstance(name, str) or not name.strip() or name.strip() != name:
                raise ValueError("loop_pass_models contains an invalid model ID")
            if not isinstance(options, dict) or set(options) - {"passes", "thinking"}:
                raise ValueError("loop_pass_models entries take passes and an optional thinking setting")
            count = options.get("passes")
            effort = options.get("thinking")
            if effort not in (None, "off", "xhigh"):
                raise ValueError("invalid loop model thinking setting")
            if type(count) is not int or count not in (1, 2, 3):
                raise ValueError("loop_pass_models supports pass counts 1, 2 or 3")
            key = name.casefold()
            if key == self.default_name and count != 2:
                raise ValueError("the canonical model must keep its two-pass default")
            if key in self.models:
                raise ValueError("loop_pass_models contains a duplicate model ID")
            self.models[key] = count
            self.thinking[key] = effort
        self.base_args = list(engine.spawn[1])
        for option in ("--loop-adapter", "--loop-passes", "--conversation-spill-dir"):
            if self.base_args.count(option) != 1 or self.base_args.index(option) + 1 >= len(self.base_args):
                raise ValueError(f"loop_pass_models requires an explicit {option} in the default engine arguments")
        if self.base_args[self.base_args.index("--loop-passes") + 1] != "2" or "--batch" in self.base_args:
            raise ValueError("loop_pass_models requires a single-slot, two-pass default")
        self.current = 2

    def count(self, req):
        name = (req or {}).get("model")
        return self.models.get(name.strip().casefold(), 2) if isinstance(name, str) else 2

    def validate_passes(self, req):
        selected = self.count(req)
        requested = req.get("loop_passes")
        if requested is not None and (type(requested) is not int or requested != selected):
            raise ValueError(f"loop_passes: the selected model uses {selected} pass(es)")

    def apply_thinking(self, req, kwargs):
        name = (req or {}).get("model")
        key = name.strip().casefold() if isinstance(name, str) else self.default_name
        effort = self.thinking.get(key, self.thinking.get(self.default_name))
        if effort is None:
            return
        kwargs["enable_thinking"] = effort != "off"
        if effort == "off":
            kwargs.pop("reasoning_effort", None)
        else:
            kwargs["reasoning_effort"] = effort

    def arguments(self, count):
        args = list(self.base_args)
        if count == 2:
            return args
        spill = args.index("--conversation-spill-dir") + 1
        root = Path(args[spill])
        args[spill] = str(root.with_name(f"{root.name}-{count}p"))
        if count == 1:
            # Control may append the tokenizer's two think IDs at startup.
            loop_options = {"--loop-adapter": 1, "--loop-passes": 1, "--loop-coda": 1,
                            "--loop-cd-omega": 1, "--loop-cd-thinking": 0, "--loop-cd-think-ids": 2}
            for option, values in loop_options.items():
                while option in args:
                    i = args.index(option)
                    del args[i:i + 1 + values]
        else:
            args[args.index("--loop-passes") + 1] = str(count)
        return args

    def select(self, engine, count):
        """Caller owns the service FIFO until the replacement engine is ready."""
        if count == self.current:
            return
        args = self.arguments(count)
        engine.unload()  # close and reap before assigning a new spawn configuration
        engine.spawn = (engine.spawn[0], args, *engine.spawn[2:])
        self.current = count  # the selected configuration also applies to recovery after a failed start
        print(f"[strata] loop model: loading {count} pass(es)", flush=True)
