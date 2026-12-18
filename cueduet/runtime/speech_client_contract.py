from cueduet.runtime.teacher_prefetch import FastSpeechClient


class RepairedSpeechClient(FastSpeechClient):
    def healthcheck(self):
        health = super().healthcheck()
        if health.get("native_text_tokenizer", {}).get("endofprompt_id") != 151646:
            raise RuntimeError("Refusing speech OPD with the old, unregistered text tokenizer")
        return health
