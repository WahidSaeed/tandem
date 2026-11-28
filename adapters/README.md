Put each downloaded distil labs LoRA adapter here, one folder per language pack:

    adapters/de-en/adapter_config.json
    adapters/de-en/adapter_model.safetensors

`scripts/serve_mt.sh` picks up every folder that has an `adapter_config.json` and serves it
as a model of the same name (`de-en`). The adapter must have been trained on the same
`BASE_MODEL` that vLLM serves.
