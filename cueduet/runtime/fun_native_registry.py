def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model("FunS2SRollout", "cueduet.runtime.fun_native_model:FunS2SRollout")
